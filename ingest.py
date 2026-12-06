"""
Data Ingestion Pipeline - Chatbot Informasi Resmi SMA Negeri 1 Geyer.

Dapat dijalankan sebagai script mandiri (`python ingest.py`) maupun dipanggil langsung
dari endpoint Admin FastAPI (`/api/admin/upload` & `/api/admin/reingest`) tanpa perlu
restart server atau memuat ulang model embedding.
"""

import logging
import os
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Konfigurasi Direktori & Model
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
CHROMA_PERSIST_DIR = Path(os.getenv("CHROMA_PERSIST_DIR", BASE_DIR / "chroma_db"))
MODEL_CACHE_DIR = Path(os.getenv("MODEL_CACHE_DIR", BASE_DIR / ".model_cache"))
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "sman1_geyer_docs")
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


def clean_text(raw_text: str) -> str:
    """
    Membersihkan teks hasil ekstraksi PDF/TXT:
    - Normalisasi karakter Unicode (NFKC).
    - Menghapus karakter non-printable / kontrol aneh (kecuali newline).
    - Merapikan spasi horizontal berlebih per baris sambil mempertahankan pemisah paragraf (\n\n).
    """
    if not raw_text:
        return ""

    text = unicodedata.normalize("NFKC", raw_text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[^\S\n\t]+", " ", text)
    text = "".join(ch for ch in text if ch == "\n" or ch == "\t" or ch.isprintable())

    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def load_documents(data_dir: Path) -> Tuple[List[Document], List[str]]:
    """Membaca semua file .pdf dan .txt dari folder data (termasuk subfolder)."""
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Direktori data tidak ditemukan: {data_dir}. "
            "Pastikan folder 'data/' sudah dibuat dan berisi dokumen sekolah."
        )

    files = sorted(
        [
            p
            for p in data_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
    )

    if not files:
        raise ValueError(
            f"Tidak ada file .pdf atau .txt yang ditemukan di dalam '{data_dir}'."
        )

    logger.info("Ditemukan %d file dokumen di '%s'.", len(files), data_dir)
    cleaned_documents: List[Document] = []
    loaded_files: List[str] = []

    for file_path in files:
        rel_path = file_path.relative_to(data_dir).as_posix()
        ext = file_path.suffix.lower()

        try:
            if ext == ".pdf":
                loader = PyPDFLoader(str(file_path))
                raw_docs = loader.load()
            elif ext == ".txt":
                loader = TextLoader(
                    str(file_path), encoding="utf-8", autodetect_encoding=True
                )
                raw_docs = loader.load()
            else:
                continue

            valid_pages = 0
            for doc in raw_docs:
                cleaned_content = clean_text(doc.page_content)
                if not cleaned_content:
                    continue

                raw_page = doc.metadata.get("page")
                page_number = (int(raw_page) + 1) if isinstance(raw_page, int) else 1

                metadata = {
                    "source": rel_path,
                    "file_type": ext.lstrip("."),
                    "page": page_number,
                }
                cleaned_documents.append(
                    Document(page_content=cleaned_content, metadata=metadata)
                )
                valid_pages += 1

            if valid_pages > 0:
                loaded_files.append(rel_path)

            logger.info(
                "Berhasil memuat '%s' (%d bagian/halaman valid).", rel_path, valid_pages
            )
        except Exception as exc:
            logger.error("Gagal membaca file '%s': %s", rel_path, exc)

    return cleaned_documents, loaded_files


def split_documents(documents: List[Document]) -> List[Document]:
    """Memecah dokumen menjadi chunks dengan ukuran 1000 karakter dan overlap 200."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(documents)

    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = idx

    logger.info(
        "Pemecahan teks selesai: %d dokumen/halaman -> %d chunks (size=%d, overlap=%d).",
        len(documents),
        len(chunks),
        CHUNK_SIZE,
        CHUNK_OVERLAP,
    )
    return chunks


def create_embeddings() -> FastEmbedEmbeddings:
    """Membuat instance FastEmbed (ONNX) menggunakan cache lokal proyek."""
    logger.info("Memuat model embedding FastEmbed (ONNX): '%s'...", EMBEDDING_MODEL_NAME)
    MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return FastEmbedEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        cache_dir=str(MODEL_CACHE_DIR),
    )


def create_chroma_client() -> chromadb.ClientAPI:
    """Membuat PersistentClient ChromaDB dengan telemetri dimatikan."""
    CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(CHROMA_PERSIST_DIR),
        settings=Settings(anonymized_telemetry=False),
    )


def run_ingestion(
    embeddings: Optional[FastEmbedEmbeddings] = None,
    chroma_client: Optional[chromadb.ClientAPI] = None,
    data_dir: Path = DATA_DIR,
) -> Dict[str, Any]:
    """
    Menjalankan alur ingestion penuh secara idempoten dan mengembalikan ringkasan statistik.
    Menerima `embeddings` dan `chroma_client` yang sudah aktif agar re-ingest dari FastAPI
    berjalan instan tanpa memuat ulang model atau memicu konflik file lock di Windows.
    """
    docs, loaded_files = load_documents(data_dir)
    if not docs:
        raise ValueError("Tidak ada konten teks valid yang dapat diproses.")

    chunks = split_documents(docs)

    active_embeddings = embeddings or create_embeddings()
    active_client = chroma_client or create_chroma_client()

    # Reset koleksi lama agar pembaruan data bersih & tidak menduplikasi chunks
    try:
        active_client.delete_collection(name=CHROMA_COLLECTION_NAME)
        logger.info(
            "Menghapus koleksi lama '%s' untuk pembaruan data bersih...",
            CHROMA_COLLECTION_NAME,
        )
    except Exception:
        # Koleksi belum ada (normal saat ingest pertama kali)
        pass

    logger.info(
        "Menyimpan %d chunks ke ChromaDB ('%s') dengan metrik Cosine Similarity...",
        len(chunks),
        CHROMA_PERSIST_DIR,
    )
    Chroma.from_documents(
        documents=chunks,
        embedding=active_embeddings,
        client=active_client,
        collection_name=CHROMA_COLLECTION_NAME,
        collection_metadata={"hnsw:space": "cosine"},
    )
    logger.info("Proses ingest selesai! Vector database siap digunakan.")

    return {
        "files_processed": len(loaded_files),
        "file_list": loaded_files,
        "pages_loaded": len(docs),
        "chunks_created": len(chunks),
        "collection_name": CHROMA_COLLECTION_NAME,
    }


def main() -> None:
    try:
        run_ingestion()
    except Exception as exc:
        logger.exception("Proses ingest gagal: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
