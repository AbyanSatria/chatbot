"""
Inti Layanan RAG & Optimasi - Chatbot SMA Negeri 1 Geyer.

Berisi:
1. Hybrid Search otomatis (Cosine Vector Similarity + Keyword BM25 dengan Reciprocal Rank Fusion).
2. Similarity & BM25 Relevance Gate untuk hemat token Groq & anti-halusinasi.
3. In-Memory LRU + TTL Response Cache untuk pertanyaan tunggal berulang.
4. Multi-Turn Chat Memory (History-Aware LCEL) berbasis session_id dengan TTL.
5. Sliding Window Rate Limiter ringan per pengguna/IP.
6. Hot-reload Vector DB + BM25 index (`reload_knowledge_base`) aman dengan asyncio.Lock.
"""

import asyncio
import logging
import re
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Tuple

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_groq import ChatGroq

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    BM25Okapi = None  # Fallback otomatis ke Vector-only jika rank-bm25 belum terpasang

from ingest import (
    CHROMA_COLLECTION_NAME,
    create_chroma_client,
    create_embeddings,
    run_ingestion,
)

logger = logging.getLogger(__name__)

# System Prompt Ketat sesuai Spesifikasi
STRICT_SYSTEM_PROMPT = (
    "Kamu adalah asisten informasi resmi SMA Negeri 1 Geyer. "
    "Jawab pertanyaan HANYA berdasarkan konteks dokumen yang diberikan. "
    "Jika informasi tidak ada di konteks, katakan maaf dan arahkan pengguna menghubungi staf Tata Usaha sekolah. "
    "Jangan mengarang jawaban.\n\n"
    "Konteks Dokumen Resmi:\n"
    "{context}"
)

# Prompt untuk mengubah pertanyaan lanjutan menjadi pertanyaan mandiri (History-Aware RAG)
CONDENSE_QUESTION_PROMPT = (
    "Tugasmu HANYA menulis ulang pertanyaan terbaru pengguna menjadi satu pertanyaan mandiri "
    "dalam bahasa Indonesia yang jelas untuk pencarian dokumen SMA Negeri 1 Geyer.\n"
    "Aturan wajib:\n"
    "1. Jika pertanyaan terbaru singkat atau merujuk pada obrolan sebelumnya (misal 'Bayar nggak?', "
    "'Syaratnya apa?', 'Kalau hari Kamis?'), WAJIB masukkan topik/subjek spesifik dari riwayat percakapan "
    "(contoh: setelah membahas PPDB lalu ditanya 'Bayar nggak?' -> "
    "'Apakah pendaftaran PPDB SMA Negeri 1 Geyer dipungut biaya?').\n"
    "2. Jika pertanyaan terbaru sudah jelas menyebut topik baru yang berbeda, kembalikan apa adanya "
    "tanpa mencampur topik lama.\n"
    "3. JANGAN menjawab pertanyaan tersebut; kembalikan HANYA satu kalimat pertanyaan saja."
)

# Pesan fallback resmi jika skor Cosine Similarity berada di bawah threshold
FALLBACK_NO_CONTEXT_MESSAGE = (
    "Maaf, informasi yang Anda tanyakan belum ditemukan pada dokumen resmi "
    "SMA Negeri 1 Geyer yang tersedia saat ini. Silakan menghubungi staf Tata Usaha "
    "SMA Negeri 1 Geyer pada jam layanan resmi untuk mendapatkan bantuan lebih lanjut."
)


# Stopwords umum bahasa Indonesia untuk tokenisasi BM25 agar kata tanya/sambung
# tidak memicu kecocokan palsu (bukan kamus singkatan manual).
INDONESIAN_STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "pada", "dengan",
    "adalah", "apa", "siapa", "kapan", "berapa", "bagaimana", "gimana", "apakah",
    "ada", "ya", "yg", "ga", "gak", "nggak", "enggak", "tidak", "bisa", "saya",
    "aku", "kamu", "anda", "nya", "saja", "aja", "atau", "sebagai", "dalam",
    "oleh", "akan", "juga", "sudah", "udah", "belum", "jika", "kalau", "kalo",
    "karena", "agar", "supaya", "lebih", "sangat", "cara", "buat", "membuat",
    "mau", "tanya", "dong", "deh", "sih", "lah", "kah", "pun", "para", "tersebut",
    "bagi", "secara", "saat", "tentang", "mengenai", "terkait", "apabila", "bila",
}


def tokenize_bm25(text: str) -> List[str]:
    """Tokenisasi ringan (huruf & angka) untuk BM25 agar singkatan/kode/angka tertangkap presisi."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [tok for tok in tokens if len(tok) >= 2 and tok not in INDONESIAN_STOPWORDS]


def strip_reasoning_tags(text: str) -> str:
    """Membersihkan tag <think>...</think> apabila model menyertakannya."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def normalize_cache_key(question: str) -> str:
    """Menormalisasi teks pertanyaan agar variasi huruf besar/spasi/tanda tanya tetap kena cache."""
    cleaned = re.sub(r"\s+", " ", question.strip().lower())
    return cleaned.rstrip("?!. ")


def format_docs(docs_with_scores: List[Tuple[Document, float]]) -> str:
    """Menggabungkan dokumen hasil retrieval terfilter menjadi teks konteks untuk LLM."""
    if not docs_with_scores:
        return "Tidak ada konteks dokumen yang relevan."

    segments = []
    for idx, (doc, score) in enumerate(docs_with_scores, start=1):
        source = doc.metadata.get("source", "tidak_diketahui")
        page = doc.metadata.get("page", 1)
        segments.append(
            f"[Sumber {idx}: {source} | Halaman {page} | Skor Kemiripan: {score:.2f}]\n"
            f"{doc.page_content}"
        )
    return "\n\n---\n\n".join(segments)


def detect_llm_fallback(answer: str) -> bool:
    """Mendeteksi apakah jawaban LLM menyatakan ketidaktahuan & mengarahkan ke Tata Usaha."""
    lowered = answer.lower()
    return ("maaf" in lowered) and ("tata usaha" in lowered)


@dataclass
class SourceItem:
    source: str
    page: int
    chunk_id: Optional[int]
    similarity_score: float
    bm25_score: float
    snippet: str


@dataclass
class RAGResult:
    question: str
    standalone_question: str
    answer: str
    sources: List[SourceItem]
    top_similarity: Optional[float]
    matched_context: bool
    cached: bool
    fallback_triggered: bool
    latency_ms: int
    session_id: Optional[str]


class TTLCache:
    """Cache LRU + TTL ringan di memori untuk pertanyaan tunggal berulang."""

    def __init__(self, max_size: int = 256, ttl_seconds: int = 3600) -> None:
        self.max_size = max(1, max_size)
        self.ttl_seconds = max(0, ttl_seconds)
        self._store: "OrderedDict[str, Tuple[float, Dict[str, Any]]]" = OrderedDict()

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        if self.ttl_seconds <= 0:
            return None
        entry = self._store.get(key)
        if entry is None:
            return None

        expires_at, value = entry
        if time.monotonic() > expires_at:
            self._store.pop(key, None)
            return None

        self._store.move_to_end(key)
        return value

    def set(self, key: str, value: Dict[str, Any]) -> None:
        if self.ttl_seconds <= 0:
            return
        expires_at = time.monotonic() + self.ttl_seconds
        self._store[key] = (expires_at, value)
        self._store.move_to_end(key)
        while len(self._store) > self.max_size:
            self._store.popitem(last=False)

    def clear(self) -> int:
        count = len(self._store)
        self._store.clear()
        return count

    def size(self) -> int:
        now = time.monotonic()
        expired = [k for k, (exp, _) in self._store.items() if now > exp]
        for k in expired:
            self._store.pop(k, None)
        return len(self._store)


class SessionMemoryStore:
    """Penyimpanan riwayat percakapan singkat per session_id dengan TTL otomatis."""

    def __init__(self, max_turns: int = 3, ttl_seconds: int = 1800) -> None:
        self.max_turns = max(1, max_turns)
        self.ttl_seconds = max(60, ttl_seconds)
        self._sessions: Dict[str, Tuple[float, List[Tuple[str, str]]]] = {}

    def _prune_expired(self) -> None:
        now = time.monotonic()
        expired_ids = [
            sid for sid, (last_active, _) in self._sessions.items()
            if (now - last_active) > self.ttl_seconds
        ]
        for sid in expired_ids:
            self._sessions.pop(sid, None)

    def get_messages(self, session_id: Optional[str]) -> List[BaseMessage]:
        if not session_id:
            return []
        self._prune_expired()
        entry = self._sessions.get(session_id)
        if not entry:
            return []

        _, turns = entry
        messages: List[BaseMessage] = []
        for user_q, ai_a in turns:
            messages.append(HumanMessage(content=user_q))
            messages.append(AIMessage(content=ai_a))
        return messages

    def add_turn(self, session_id: Optional[str], question: str, answer: str) -> None:
        if not session_id:
            return
        self._prune_expired()
        now = time.monotonic()
        turns = self._sessions.get(session_id, (now, []))[1]
        turns.append((question, answer))
        if len(turns) > self.max_turns:
            turns = turns[-self.max_turns :]
        self._sessions[session_id] = (now, turns)

    def clear_session(self, session_id: str) -> bool:
        return self._sessions.pop(session_id, None) is not None

    def active_count(self) -> int:
        self._prune_expired()
        return len(self._sessions)


class SlidingWindowRateLimiter:
    """Rate limiter ringan per kunci klien (IP / nomor WA) dalam jendela 60 detik."""

    def __init__(self, max_requests_per_minute: int = 20) -> None:
        self.max_requests = max(1, max_requests_per_minute)
        self.window_seconds = 60.0
        self._hits: Dict[str, Deque[float]] = {}

    def check(self, client_key: str) -> Tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        bucket = self._hits.setdefault(client_key, deque())

        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= self.max_requests:
            retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
            return False, retry_after

        bucket.append(now)
        return True, 0


class SchoolRAGService:
    """Service utama yang mengelola Embedding, ChromaDB, BM25 Hybrid Search, LCEL, Cache, dan Memory."""

    def __init__(
        self,
        *,
        groq_api_key: str,
        groq_model_name: str,
        top_k: int = 3,
        similarity_threshold: float = 0.35,
        bm25_min_score: float = 2.0,
        cache_ttl_seconds: int = 3600,
        cache_max_size: int = 256,
        max_history_turns: int = 3,
        session_ttl_seconds: int = 1800,
    ) -> None:
        self.groq_api_key = groq_api_key
        self.groq_model_name = groq_model_name
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        self.bm25_min_score = bm25_min_score

        self.cache = TTLCache(max_size=cache_max_size, ttl_seconds=cache_ttl_seconds)
        self.memory = SessionMemoryStore(
            max_turns=max_history_turns, ttl_seconds=session_ttl_seconds
        )
        self.ingest_lock = asyncio.Lock()

        # 1. Muat FastEmbed (ONNX), Chroma PersistentClient, & Indeks BM25 otomatis
        self.embeddings = create_embeddings()
        self.chroma_client = create_chroma_client()
        self.vectorstore: Optional[Chroma] = self._connect_vectorstore()
        self.bm25_docs: List[Document] = []
        self.bm25_index: Optional[Any] = None
        self._build_bm25_index()

        # 2. Inisialisasi Groq LLM & LCEL chains jika API key valid
        self.llm: Optional[ChatGroq] = None
        self.condense_chain: Optional[Runnable] = None
        self.answer_chain: Optional[Runnable] = None

        if self.is_groq_configured:
            self.llm = ChatGroq(
                api_key=self.groq_api_key,
                model=self.groq_model_name,
                reasoning_effort="low",
                temperature=0.0,
                max_tokens=1024,
            )
            self._build_lcel_chains()
            logger.info(
                "RAG LCEL Service siap! Model='%s', hybrid_bm25=%s, threshold=%.2f, top_k=%d.",
                self.groq_model_name,
                self.bm25_index is not None,
                self.similarity_threshold,
                self.top_k,
            )
        else:
            logger.warning(
                "GROQ_API_KEY belum dikonfigurasi dengan benar di file .env!"
            )

    @property
    def is_groq_configured(self) -> bool:
        return bool(self.groq_api_key and not self.groq_api_key.startswith("gsk_isi_"))

    def _connect_vectorstore(self) -> Optional[Chroma]:
        try:
            vs = Chroma(
                client=self.chroma_client,
                embedding_function=self.embeddings,
                collection_name=CHROMA_COLLECTION_NAME,
                collection_metadata={"hnsw:space": "cosine"},
            )
            count = vs._collection.count()
            logger.info(
                "Terhubung ke ChromaDB ('%s') dengan total %d chunks.",
                CHROMA_COLLECTION_NAME,
                count,
            )
            if count == 0:
                logger.warning(
                    "Koleksi ChromaDB masih kosong! Jalankan `python ingest.py` atau upload via Admin API."
                )
            return vs
        except Exception as exc:
            logger.warning("Gagal menghubungkan ChromaDB saat startup: %s", exc)
            return None

    def _build_lcel_chains(self) -> None:
        assert self.llm is not None

        condense_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", CONDENSE_QUESTION_PROMPT),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{question}"),
            ]
        )
        self.condense_chain = (
            condense_prompt
            | self.llm
            | StrOutputParser()
            | RunnableLambda(strip_reasoning_tags)
        )

        answer_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", STRICT_SYSTEM_PROMPT),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{question}"),
            ]
        )
        self.answer_chain = (
            answer_prompt
            | self.llm
            | StrOutputParser()
            | RunnableLambda(strip_reasoning_tags)
        )

    def get_chunk_count(self) -> int:
        if self.vectorstore is None:
            return 0
        try:
            return int(self.vectorstore._collection.count())
        except Exception:
            return 0

    def _build_bm25_index(self) -> None:
        """Membangun indeks BM25 di memori secara otomatis dari isi koleksi ChromaDB."""
        self.bm25_docs = []
        self.bm25_index = None

        if BM25Okapi is None:
            logger.warning(
                "Library 'rank-bm25' belum terpasang; berjalan dalam mode Vector-only. "
                "Jalankan `pip install rank-bm25` untuk mengaktifkan Hybrid Search."
            )
            return

        if self.vectorstore is None or self.get_chunk_count() == 0:
            return

        try:
            raw = self.vectorstore._collection.get(include=["documents", "metadatas"])
            raw_docs = raw.get("documents") or []
            raw_metas = raw.get("metadatas") or []

            tokenized_corpus: List[List[str]] = []
            for text, meta in zip(raw_docs, raw_metas):
                if not text:
                    continue
                self.bm25_docs.append(Document(page_content=text, metadata=meta or {}))
                tokenized_corpus.append(tokenize_bm25(text))

            if tokenized_corpus:
                self.bm25_index = BM25Okapi(tokenized_corpus)
                logger.info(
                    "Indeks Hybrid BM25 otomatis siap (%d chunks terindeks).",
                    len(self.bm25_docs),
                )
        except Exception as exc:
            logger.warning("Gagal membangun indeks BM25 (fallback ke Vector-only): %s", exc)

    def _doc_key(self, doc: Document) -> Tuple[str, int, Any, str]:
        """Kunci unik tiap chunk agar hasil Vector & BM25 dapat digabungkan tanpa duplikat."""
        return (
            str(doc.metadata.get("source", "")),
            int(doc.metadata.get("page", 1)),
            doc.metadata.get("chunk_id"),
            doc.page_content[:80],
        )

    def _hybrid_retrieve(
        self, query: str
    ) -> Tuple[List[Tuple[Document, float, float]], Optional[float]]:
        """
        Hybrid Retrieval (Cosine Similarity + BM25 Keyword dengan Reciprocal Rank Fusion):
        - Menangkap makna kalimat (Vector) sekaligus singkatan/angka persis (BM25).
        - Tetap menerapkan Relevance Gate agar pertanyaan di luar topik langsung fallback TU.
        """
        assert self.vectorstore is not None
        candidate_k = max(self.top_k * 2, 6)

        # 1. Pencarian Vector (Cosine Similarity)
        raw_vector = self.vectorstore.similarity_search_with_score(query, k=candidate_k)
        vector_candidates: Dict[Tuple[str, int, Any, str], Tuple[int, Document, float]] = {}
        top_similarity: Optional[float] = None

        for rank, (doc, distance) in enumerate(raw_vector, start=1):
            sim = round(1.0 - float(distance), 4)
            if top_similarity is None or sim > top_similarity:
                top_similarity = sim
            vector_candidates[self._doc_key(doc)] = (rank, doc, sim)

        # 2. Pencarian Keyword (BM25) jika aktif
        bm25_candidates: Dict[Tuple[str, int, Any, str], Tuple[int, Document, float]] = {}
        if self.bm25_index is not None and self.bm25_docs:
            query_tokens = tokenize_bm25(query)
            if query_tokens:
                scores = self.bm25_index.get_scores(query_tokens)
                scored_indices = sorted(
                    ((idx, float(sc)) for idx, sc in enumerate(scores) if sc > 0.0),
                    key=lambda item: item[1],
                    reverse=True,
                )[:candidate_k]

                for rank, (idx, sc) in enumerate(scored_indices, start=1):
                    doc = self.bm25_docs[idx]
                    bm25_candidates[self._doc_key(doc)] = (rank, doc, round(sc, 4))

        # 3. Gabungkan kandidat dengan Reciprocal Rank Fusion (RRF) & Relevance Gate
        all_keys = set(vector_candidates.keys()) | set(bm25_candidates.keys())
        fused_results: List[Tuple[float, Document, float, float]] = []
        rrf_k = 60.0

        for key in all_keys:
            vec_entry = vector_candidates.get(key)
            bm25_entry = bm25_candidates.get(key)

            doc = vec_entry[1] if vec_entry is not None else bm25_entry[1]  # type: ignore[index]
            vec_sim = vec_entry[2] if vec_entry is not None else 0.0
            bm25_sc = bm25_entry[2] if bm25_entry is not None else 0.0

            # Relevance Gate: lolos jika kemiripan makna >= threshold ATAU kecocokan keyword BM25 kuat
            if vec_sim < self.similarity_threshold and bm25_sc < self.bm25_min_score:
                continue

            rrf_score = 0.0
            if vec_entry is not None:
                rrf_score += 0.55 / (rrf_k + vec_entry[0])
            if bm25_entry is not None:
                rrf_score += 0.45 / (rrf_k + bm25_entry[0])

            fused_results.append((rrf_score, doc, vec_sim, bm25_sc))

        fused_results.sort(key=lambda item: item[0], reverse=True)
        top_docs = [
            (doc, vec_sim, bm25_sc)
            for _, doc, vec_sim, bm25_sc in fused_results[: self.top_k]
        ]
        return top_docs, top_similarity

    async def reload_knowledge_base(self) -> Dict[str, Any]:
        """
        Menjalankan ulang ingestion secara live tanpa restart server:
        - Menggunakan asyncio.Lock agar aman jika ada request bersamaan.
        - Menghubungkan ulang vectorstore ke koleksi baru & membangun ulang indeks BM25.
        - Mengosongkan Response Cache agar tidak menyajikan data lama (stale).
        """
        async with self.ingest_lock:
            stats = await asyncio.to_thread(
                run_ingestion,
                self.embeddings,
                self.chroma_client,
            )
            self.vectorstore = self._connect_vectorstore()
            self._build_bm25_index()
            cleared_cache = self.cache.clear()
            stats["cache_entries_cleared"] = cleared_cache
            stats["hybrid_bm25_ready"] = self.bm25_index is not None
            return stats

    def _build_source_items(
        self, docs_with_scores: List[Tuple[Document, float, float]]
    ) -> List[SourceItem]:
        items: List[SourceItem] = []
        for doc, vec_sim, bm25_sc in docs_with_scores:
            snippet = doc.page_content[:220].replace("\n", " ").strip()
            if len(doc.page_content) > 220:
                snippet += "..."
            items.append(
                SourceItem(
                    source=str(doc.metadata.get("source", "tidak_diketahui")),
                    page=int(doc.metadata.get("page", 1)),
                    chunk_id=doc.metadata.get("chunk_id"),
                    similarity_score=vec_sim,
                    bm25_score=bm25_sc,
                    snippet=snippet,
                )
            )
        return items

    async def ask(
        self,
        question: str,
        session_id: Optional[str] = None,
    ) -> RAGResult:
        """Menjalankan alur lengkap: Cache -> History Rewrite -> Similarity Threshold -> LCEL LLM."""
        start_time = time.perf_counter()

        if self.vectorstore is None or self.get_chunk_count() == 0:
            raise RuntimeError(
                "Vector database belum terisi. Jalankan `python ingest.py` atau unggah dokumen via Admin API."
            )
        if self.answer_chain is None or self.condense_chain is None:
            raise RuntimeError(
                "GROQ_API_KEY belum dikonfigurasi dengan benar di file .env."
            )

        chat_history = self.memory.get_messages(session_id)
        is_single_turn = len(chat_history) == 0
        cache_key = normalize_cache_key(question)

        # 1. Cek Response Cache (hanya untuk pertanyaan tunggal tanpa riwayat sebelumnya)
        if is_single_turn:
            cached_entry = self.cache.get(cache_key)
            if cached_entry is not None:
                latency_ms = max(1, int((time.perf_counter() - start_time) * 1000))
                logger.info(
                    "CACHE HIT (%d ms) untuk pertanyaan: '%s'", latency_ms, question
                )
                # Jika user mengirim session_id pada turn pertama, tetap catat agar turn ke-2 nyambung
                self.memory.add_turn(session_id, question, cached_entry["answer"])
                return RAGResult(
                    question=question,
                    standalone_question=cached_entry["standalone_question"],
                    answer=cached_entry["answer"],
                    sources=cached_entry["sources"],
                    top_similarity=cached_entry["top_similarity"],
                    matched_context=cached_entry["matched_context"],
                    cached=True,
                    fallback_triggered=cached_entry["fallback_triggered"],
                    latency_ms=latency_ms,
                    session_id=session_id,
                )

        # 2. Multi-Turn Contextualization (hanya jika ada riwayat percakapan sebelumnya)
        standalone_question = question
        if not is_single_turn:
            rewritten = await self.condense_chain.ainvoke(
                {"chat_history": chat_history, "question": question}
            )
            if rewritten:
                standalone_question = rewritten
                logger.info(
                    "Multi-turn rewrite [%s]: '%s' -> '%s'",
                    session_id,
                    question,
                    standalone_question,
                )

        # 3. Hybrid Retrieval (Cosine Similarity + Keyword BM25 + Relevance Gate)
        filtered_docs, top_similarity = await asyncio.to_thread(
            self._hybrid_retrieve,
            standalone_question,
        )

        # 4. Smart Guardrail: Jika semua skor di bawah threshold Vector & BM25, fallback TU tanpa panggil Groq
        if not filtered_docs:
            latency_ms = max(1, int((time.perf_counter() - start_time) * 1000))
            logger.info(
                "THRESHOLD FALLBACK (top_sim=%s < %.2f, bm25 < %.2f, %d ms) - Hemat token Groq untuk: '%s'",
                top_similarity,
                self.similarity_threshold,
                self.bm25_min_score,
                latency_ms,
                standalone_question,
            )
            result = RAGResult(
                question=question,
                standalone_question=standalone_question,
                answer=FALLBACK_NO_CONTEXT_MESSAGE,
                sources=[],
                top_similarity=top_similarity,
                matched_context=False,
                cached=False,
                fallback_triggered=True,
                latency_ms=latency_ms,
                session_id=session_id,
            )
            if is_single_turn:
                self.cache.set(
                    cache_key,
                    {
                        "standalone_question": result.standalone_question,
                        "answer": result.answer,
                        "sources": result.sources,
                        "top_similarity": result.top_similarity,
                        "matched_context": result.matched_context,
                        "fallback_triggered": result.fallback_triggered,
                    },
                )
            return result

        # 5. Bangun Konteks & Panggil LCEL Answer Chain
        context_str = format_docs([(doc, sim) for doc, sim, _ in filtered_docs])
        answer = await self.answer_chain.ainvoke(
            {
                "context": context_str,
                "chat_history": chat_history,
                "question": standalone_question,
            }
        )

        sources = self._build_source_items(filtered_docs)
        fallback_triggered = detect_llm_fallback(answer)
        latency_ms = max(1, int((time.perf_counter() - start_time) * 1000))

        # 6. Simpan ke Multi-Turn Memory & Response Cache
        self.memory.add_turn(session_id, question, answer)
        if is_single_turn:
            self.cache.set(
                cache_key,
                {
                    "standalone_question": standalone_question,
                    "answer": answer,
                    "sources": sources,
                    "top_similarity": top_similarity,
                    "matched_context": True,
                    "fallback_triggered": fallback_triggered,
                },
            )

        return RAGResult(
            question=question,
            standalone_question=standalone_question,
            answer=answer,
            sources=sources,
            top_similarity=top_similarity,
            matched_context=True,
            cached=False,
            fallback_triggered=fallback_triggered,
            latency_ms=latency_ms,
            session_id=session_id,
        )
