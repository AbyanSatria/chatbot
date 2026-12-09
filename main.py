"""
Backend API & RAG Inference Server - Chatbot Layanan Informasi SMA Negeri 1 Geyer.

Fitur Lengkap (6 Modul Optimasi & Produksi):
1. Similarity Score Threshold (hemat token Groq & anti-halusinasi).
2. In-Memory LRU + TTL Response Cache (respons instan untuk pertanyaan berulang).
3. Multi-Turn Chat Memory (percakapan bersambung via session_id opsional).
4. Admin API Upload PDF/TXT & Live Re-Ingest tanpa restart server (proteksi X-API-Key).
5. Log Pertanyaan & Analitik (SQLite lokal, privasi session_id ter-hash).
6. WhatsApp Cloud API Webhook dengan FastAPI BackgroundTasks & Rate Limiting.
"""

import logging
import os
import re
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from dotenv import load_dotenv
from fastapi import (
    BackgroundTasks,
    Body,
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, RedirectResponse
from pydantic import BaseModel, Field, field_validator

from analytics import AnalyticsStore
from ingest import DATA_DIR, EMBEDDING_MODEL_NAME, SUPPORTED_EXTENSIONS
from rag_service import RAGResult, SchoolRAGService, SlidingWindowRateLimiter

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# =====================================================================
# KONFIGURASI SISTEM (BISA DIATUR LEWAT .env TANPA UBAH KODE)
# =====================================================================
BASE_DIR = Path(__file__).resolve().parent

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL_NAME", "openai/gpt-oss-20b")

TOP_K_RETRIEVAL = int(os.getenv("TOP_K_RETRIEVAL", "3"))
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.35"))
BM25_MIN_SCORE = float(os.getenv("BM25_MIN_SCORE", "2.0"))

CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "3600"))
CACHE_MAX_SIZE = int(os.getenv("CACHE_MAX_SIZE", "256"))

MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "3"))
SESSION_TTL_SECONDS = int(os.getenv("SESSION_TTL_SECONDS", "1800"))

RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "20"))

ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "sman1geyer_admin_secret_key")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
ANALYTICS_DB_PATH = Path(
    os.getenv("ANALYTICS_DB_PATH", BASE_DIR / "logs" / "chat_logs.db")
)

RAW_CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*")
CORS_ORIGINS = (
    ["*"]
    if RAW_CORS_ORIGINS.strip() == "*"
    else [origin.strip() for origin in RAW_CORS_ORIGINS.split(",") if origin.strip()]
)

WHATSAPP_VERIFY_TOKEN = os.getenv(
    "WHATSAPP_VERIFY_TOKEN", "sman1geyer_webhook_secret_token"
)
WHATSAPP_ACCESS_TOKEN = os.getenv("WHATSAPP_ACCESS_TOKEN", "")
WHATSAPP_PHONE_NUMBER_ID = os.getenv("WHATSAPP_PHONE_NUMBER_ID", "")


# =====================================================================
# SKEMA REQUEST & RESPONSE (PYDANTIC V2)
# =====================================================================
class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=2,
        max_length=1000,
        description="Pertanyaan pengguna terkait layanan informasi SMA Negeri 1 Geyer.",
        examples=["Apa seragam hari Jumat di SMA Negeri 1 Geyer?"],
    )
    session_id: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=100,
        description="ID sesi opsional untuk mengaktifkan percakapan bersambung (multi-turn).",
        examples=["siswa-01"],
    )

    @field_validator("question")
    @classmethod
    def validate_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Pertanyaan tidak boleh kosong.")
        return cleaned

    @field_validator("session_id")
    @classmethod
    def normalize_session_id(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class SourceDocument(BaseModel):
    source: str = Field(..., description="Nama file dokumen sumber.")
    page: int = Field(..., description="Nomor halaman pada dokumen sumber.")
    chunk_id: Optional[int] = Field(None, description="ID urutan potongan teks.")
    similarity_score: float = Field(..., description="Skor Cosine Similarity Vector (0.0 - 1.0).")
    bm25_score: float = Field(..., description="Skor kecocokan kata kunci BM25 (Hybrid Search).")
    snippet: str = Field(..., description="Cuplikan isi teks yang dirujuk.")


class ChatResponse(BaseModel):
    question: str
    standalone_question: str
    answer: str
    sources: List[SourceDocument]
    top_similarity: Optional[float]
    matched_context: bool
    cached: bool
    fallback_triggered: bool
    latency_ms: int
    session_id: Optional[str]


# =====================================================================
# HELPER KEAMANAN & VALIDASI
# =====================================================================
def verify_admin_api_key(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")
) -> None:
    """Dependency autentikasi untuk seluruh endpoint /api/admin/*."""
    if not x_api_key or not secrets.compare_digest(x_api_key, ADMIN_API_KEY):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Akses ditolak. Header X-API-Key tidak valid atau belum diisi.",
        )


def sanitize_filename(raw_filename: str) -> str:
    """Membersihkan nama file unggahan untuk mencegah path traversal & karakter berbahaya."""
    base_name = Path(raw_filename).name
    stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(base_name).stem).strip("._")
    ext = Path(base_name).suffix.lower()
    if not stem:
        stem = "dokumen_sekolah"
    return f"{stem}{ext}"


def extract_client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def to_chat_response(result: RAGResult) -> ChatResponse:
    return ChatResponse(
        question=result.question,
        standalone_question=result.standalone_question,
        answer=result.answer,
        sources=[
            SourceDocument(
                source=item.source,
                page=item.page,
                chunk_id=item.chunk_id,
                similarity_score=item.similarity_score,
                bm25_score=item.bm25_score,
                snippet=item.snippet,
            )
            for item in result.sources
        ],
        top_similarity=result.top_similarity,
        matched_context=result.matched_context,
        cached=result.cached,
        fallback_triggered=result.fallback_triggered,
        latency_ms=result.latency_ms,
        session_id=result.session_id,
    )


# =====================================================================
# FASTAPI LIFESPAN & INISIALISASI APLIKASI
# =====================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Memulai inisialisasi backend Chatbot SMA Negeri 1 Geyer...")

    app.state.analytics = AnalyticsStore(db_path=ANALYTICS_DB_PATH)
    app.state.rate_limiter = SlidingWindowRateLimiter(
        max_requests_per_minute=RATE_LIMIT_PER_MINUTE
    )
    app.state.rag_service = SchoolRAGService(
        groq_api_key=GROQ_API_KEY,
        groq_model_name=GROQ_MODEL_NAME,
        top_k=TOP_K_RETRIEVAL,
        similarity_threshold=SIMILARITY_THRESHOLD,
        bm25_min_score=BM25_MIN_SCORE,
        cache_ttl_seconds=CACHE_TTL_SECONDS,
        cache_max_size=CACHE_MAX_SIZE,
        max_history_turns=MAX_HISTORY_TURNS,
        session_ttl_seconds=SESSION_TTL_SECONDS,
    )

    yield
    logger.info("Menutup server API Chatbot SMA Negeri 1 Geyer.")


app = FastAPI(
    title="API Chatbot Informasi Resmi SMA Negeri 1 Geyer",
    description=(
        "Backend sistem layanan informasi sekolah berbasis RAG (FastAPI + LangChain LCEL "
        "+ FastEmbed ONNX + ChromaDB Cosine Similarity + Groq API)."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=CORS_ORIGINS != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================================================================
# ENDPOINT SISTEM & CHAT UTAMA
# =====================================================================
@app.get("/", include_in_schema=False)
async def root_redirect() -> RedirectResponse:
    """Mengarahkan pengunjung URL utama (/) otomatis ke halaman dokumentasi /docs."""
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["System"])
async def health_check(request: Request) -> Dict[str, Any]:
    """Memeriksa status kesiapan server, ChromaDB, cache, memori sesi, dan konfigurasi."""
    rag: SchoolRAGService = request.app.state.rag_service
    chunk_count = rag.get_chunk_count()
    groq_ready = rag.is_groq_configured

    return {
        "status": "ok" if (chunk_count > 0 and groq_ready) else "degraded",
        "school": "SMA Negeri 1 Geyer",
        "llm_model": GROQ_MODEL_NAME,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "vector_chunks_loaded": chunk_count,
        "hybrid_bm25_enabled": rag.bm25_index is not None,
        "groq_api_configured": groq_ready,
        "similarity_threshold": SIMILARITY_THRESHOLD,
        "bm25_min_score": BM25_MIN_SCORE,
        "cache_entries": rag.cache.size(),
        "active_chat_sessions": rag.memory.active_count(),
        "rate_limit_per_minute": RATE_LIMIT_PER_MINUTE,
    }


@app.post("/api/chat", response_model=ChatResponse, tags=["RAG Chat"])
async def chat_endpoint(payload: ChatRequest, request: Request) -> ChatResponse:
    """
    Endpoint utama tanya-jawab informasi sekolah berbasis RAG:
    - Mendukung pertanyaan tunggal (ter-cache) maupun percakapan bersambung via `session_id`.
    - Dilindungi Rate Limiter dan Similarity Threshold.
    """
    limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
    client_key = f"ip:{extract_client_ip(request)}"
    allowed, retry_after = limiter.check(client_key)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                f"Terlalu banyak permintaan. Silakan coba lagi dalam {retry_after} detik."
            ),
            headers={"Retry-After": str(retry_after)},
        )

    rag: SchoolRAGService = request.app.state.rag_service
    analytics: AnalyticsStore = request.app.state.analytics

    try:
        result = await rag.ask(
            question=payload.question,
            session_id=payload.session_id,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Gagal memproses pertanyaan di pipeline RAG: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Terjadi kendala saat menghubungi penyedia LLM: {str(exc)}",
        ) from exc

    analytics.log_interaction(
        channel="web",
        session_id=payload.session_id or client_key,
        question=result.question,
        standalone_question=result.standalone_question,
        answer=result.answer,
        top_similarity=result.top_similarity,
        matched_context=result.matched_context,
        cached=result.cached,
        fallback_triggered=result.fallback_triggered,
        latency_ms=result.latency_ms,
        sources=[src.source for src in result.sources],
    )

    return to_chat_response(result)


@app.delete("/api/chat/session/{session_id}", tags=["RAG Chat"])
async def reset_chat_session(session_id: str, request: Request) -> Dict[str, Any]:
    """Menghapus riwayat percakapan (Multi-Turn Memory) untuk session_id tertentu."""
    rag: SchoolRAGService = request.app.state.rag_service
    existed = rag.memory.clear_session(session_id)
    return {
        "session_id": session_id,
        "cleared": existed,
        "message": (
            "Riwayat percakapan berhasil dihapus."
            if existed
            else "Sesi tidak ditemukan atau sudah kedaluwarsa."
        ),
    }


# =====================================================================
# ENDPOINT ADMIN (UPLOAD PDF/TXT, LIVE RE-INGEST, ANALITIK)
# =====================================================================
@app.get(
    "/api/admin/documents",
    dependencies=[Depends(verify_admin_api_key)],
    tags=["Admin"],
)
async def list_documents() -> Dict[str, Any]:
    """Menampilkan daftar seluruh dokumen (.pdf / .txt) yang tersimpan di folder data/."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(
        [
            p
            for p in DATA_DIR.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
    )
    items = [
        {
            "filename": p.relative_to(DATA_DIR).as_posix(),
            "size_kb": round(p.stat().st_size / 1024.0, 2),
        }
        for p in files
    ]
    return {"total_files": len(items), "documents": items}


@app.post(
    "/api/admin/upload",
    dependencies=[Depends(verify_admin_api_key)],
    tags=["Admin"],
)
async def upload_document(
    request: Request,
    file: UploadFile = File(..., description="File dokumen resmi sekolah (.pdf atau .txt)"),
    auto_reingest: bool = Query(
        default=True,
        description="Jika true, langsung memperbarui ChromaDB dan membersihkan cache.",
    ),
) -> Dict[str, Any]:
    """Mengunggah dokumen baru ke folder data/ dan langsung melakukan live re-ingest."""
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Nama file tidak boleh kosong.",
        )

    safe_name = sanitize_filename(file.filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Format file '{ext}' tidak didukung. Gunakan file .pdf atau .txt.",
        )

    content = await file.read()
    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    if len(content) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File yang diunggah kosong.",
        )
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Ukuran file melebihi batas maksimal {MAX_UPLOAD_MB} MB.",
        )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    target_path = (DATA_DIR / safe_name).resolve()
    if DATA_DIR.resolve() not in target_path.parents:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Nama file tidak valid.",
        )

    target_path.write_bytes(content)
    logger.info("Admin mengunggah dokumen '%s' (%d bytes).", safe_name, len(content))

    ingest_summary = None
    if auto_reingest:
        rag: SchoolRAGService = request.app.state.rag_service
        try:
            ingest_summary = await rag.reload_knowledge_base()
        except Exception as exc:
            logger.exception("Live re-ingest gagal setelah upload '%s': %s", safe_name, exc)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"File tersimpan, tetapi gagal melakukan re-ingest: {str(exc)}",
            ) from exc

    return {
        "status": "uploaded",
        "filename": safe_name,
        "size_kb": round(len(content) / 1024.0, 2),
        "auto_reingest": auto_reingest,
        "ingest_summary": ingest_summary,
    }


@app.post(
    "/api/admin/reingest",
    dependencies=[Depends(verify_admin_api_key)],
    tags=["Admin"],
)
async def trigger_reingest(request: Request) -> Dict[str, Any]:
    """Memicu pembaruan indeks ChromaDB dan mengosongkan cache secara live tanpa restart."""
    rag: SchoolRAGService = request.app.state.rag_service
    try:
        summary = await rag.reload_knowledge_base()
    except Exception as exc:
        logger.exception("Manual live re-ingest gagal: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Gagal menjalankan re-ingest: {str(exc)}",
        ) from exc

    return {"status": "reingested", "summary": summary}


@app.delete(
    "/api/admin/documents/{filename}",
    dependencies=[Depends(verify_admin_api_key)],
    tags=["Admin"],
)
async def delete_document(
    filename: str,
    request: Request,
    auto_reingest: bool = Query(default=True),
) -> Dict[str, Any]:
    """Menghapus dokumen tertentu dari folder data/ dan memperbarui indeks ChromaDB."""
    safe_name = Path(filename).name
    target_path = (DATA_DIR / safe_name).resolve()

    if DATA_DIR.resolve() not in target_path.parents or not target_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Dokumen '{safe_name}' tidak ditemukan di folder data/.",
        )

    target_path.unlink()
    logger.info("Admin menghapus dokumen '%s'.", safe_name)

    ingest_summary = None
    if auto_reingest:
        rag: SchoolRAGService = request.app.state.rag_service
        try:
            ingest_summary = await rag.reload_knowledge_base()
        except ValueError as exc:
            # Jika semua file sudah dihapus, kosongkan cache & beri info jelas
            rag.cache.clear()
            ingest_summary = {"warning": str(exc)}

    return {
        "status": "deleted",
        "filename": safe_name,
        "ingest_summary": ingest_summary,
    }


@app.get(
    "/api/admin/analytics",
    dependencies=[Depends(verify_admin_api_key)],
    tags=["Admin"],
)
async def get_analytics(
    request: Request,
    recent_limit: int = Query(default=15, ge=1, le=100),
    unanswered_limit: int = Query(default=15, ge=1, le=100),
) -> Dict[str, Any]:
    """Menampilkan statistik pertanyaan, cache hit rate, dan daftar pertanyaan tak terjawab."""
    analytics: AnalyticsStore = request.app.state.analytics
    return analytics.get_summary(
        recent_limit=recent_limit,
        unanswered_limit=unanswered_limit,
    )


# =====================================================================
# WHATSAPP CLOUD API WEBHOOK (ASYNC BACKGROUND TASKS + RATE LIMIT)
# =====================================================================
async def send_whatsapp_text_message(recipient_wa_id: str, message_body: str) -> None:
    """Mengirim balasan pesan teks melalui WhatsApp Cloud API (atau log simulasi jika token kosong)."""
    if (
        not WHATSAPP_ACCESS_TOKEN
        or not WHATSAPP_PHONE_NUMBER_ID
        or WHATSAPP_ACCESS_TOKEN.startswith("isi_")
    ):
        logger.info(
            "[Simulasi Balasan WhatsApp -> %s]: %s",
            recipient_wa_id,
            message_body,
        )
        return

    url = f"https://graph.facebook.com/v21.0/{WHATSAPP_PHONE_NUMBER_ID}/messages"
    headers = {
        "Authorization": f"Bearer {WHATSAPP_ACCESS_TOKEN}",
        "Content-Type": "application/json",
    }
    json_payload = {
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": recipient_wa_id,
        "type": "text",
        "text": {"preview_url": False, "body": message_body},
    }

    async with httpx.AsyncClient(timeout=15.0) as client:
        response = await client.post(url, headers=headers, json=json_payload)
        if response.status_code >= 400:
            logger.error(
                "Gagal mengirim pesan WhatsApp (%d): %s",
                response.status_code,
                response.text,
            )


async def process_whatsapp_message(
    *,
    sender_wa_id: str,
    user_question: str,
    rag: SchoolRAGService,
    analytics: AnalyticsStore,
    limiter: SlidingWindowRateLimiter,
) -> None:
    """Tugas latar belakang (BackgroundTask) untuk memproses pesan WhatsApp tanpa memblokir Meta."""
    wa_session_id = f"wa:{sender_wa_id}"

    allowed, retry_after = limiter.check(wa_session_id)
    if not allowed:
        await send_whatsapp_text_message(
            sender_wa_id,
            f"Mohon maaf, batas pengiriman pesan tercapai. Silakan coba kembali dalam {retry_after} detik.",
        )
        return

    try:
        result = await rag.ask(question=user_question, session_id=wa_session_id)
        analytics.log_interaction(
            channel="whatsapp",
            session_id=wa_session_id,
            question=result.question,
            standalone_question=result.standalone_question,
            answer=result.answer,
            top_similarity=result.top_similarity,
            matched_context=result.matched_context,
            cached=result.cached,
            fallback_triggered=result.fallback_triggered,
            latency_ms=result.latency_ms,
            sources=[src.source for src in result.sources],
        )
        await send_whatsapp_text_message(sender_wa_id, result.answer)
    except Exception as exc:
        logger.exception("Gagal memproses pesan WhatsApp dari %s: %s", sender_wa_id, exc)
        await send_whatsapp_text_message(
            sender_wa_id,
            "Maaf, sistem layanan informasi sedang mengalami kendala sementara. "
            "Silakan coba beberapa saat lagi atau hubungi staf Tata Usaha sekolah.",
        )


@app.get("/webhook", tags=["WhatsApp Webhook"])
async def verify_whatsapp_webhook(
    hub_mode: Optional[str] = Query(None, alias="hub.mode"),
    hub_verify_token: Optional[str] = Query(None, alias="hub.verify_token"),
    hub_challenge: Optional[str] = Query(None, alias="hub.challenge"),
):
    """Endpoint verifikasi webhook (GET) untuk Meta WhatsApp Cloud API."""
    if hub_mode == "subscribe" and hub_verify_token == WHATSAPP_VERIFY_TOKEN:
        logger.info("Verifikasi Webhook WhatsApp berhasil.")
        return PlainTextResponse(content=hub_challenge or "", status_code=200)

    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Token verifikasi webhook WhatsApp tidak valid.",
    )


@app.post("/webhook", tags=["WhatsApp Webhook"])
async def receive_whatsapp_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
    body: Dict[str, Any] = Body(
        ...,
        description="Payload JSON webhook dari Meta WhatsApp Cloud API.",
        examples=[
            {
                "entry": [
                    {
                        "changes": [
                            {
                                "value": {
                                    "messages": [
                                        {
                                            "from": "628123456789",
                                            "type": "text",
                                            "text": {
                                                "body": "Berapa kuota siswa eligible SNBP di SMA Negeri 1 Geyer?"
                                            },
                                        }
                                    ]
                                }
                            }
                        ]
                    }
                ]
            }
        ],
    ),
) -> Dict[str, Any]:
    """
    Endpoint penerima pesan masuk (POST) dari WhatsApp Cloud API.
    Langsung membalas HTTP 200 ke Meta dan mengeksekusi RAG secara asinkron di BackgroundTasks.
    """
    rag: SchoolRAGService = request.app.state.rag_service
    analytics: AnalyticsStore = request.app.state.analytics
    limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter

    queued_messages = 0
    for entry in body.get("entry", []):
        for change in entry.get("changes", []):
            value = change.get("value", {})
            for msg in value.get("messages", []):
                sender_wa_id = msg.get("from")
                if msg.get("type") == "text" and sender_wa_id:
                    user_question = msg.get("text", {}).get("body", "").strip()
                    if user_question:
                        logger.info(
                            "Pesan WhatsApp masuk dari %s diantrekan ke BackgroundTasks.",
                            sender_wa_id,
                        )
                        background_tasks.add_task(
                            process_whatsapp_message,
                            sender_wa_id=sender_wa_id,
                            user_question=user_question,
                            rag=rag,
                            analytics=analytics,
                            limiter=limiter,
                        )
                        queued_messages += 1

    return {"status": "EVENT_RECEIVED", "queued_messages": queued_messages}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
