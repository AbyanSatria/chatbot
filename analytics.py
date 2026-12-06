"""
Modul Pencatatan Log & Analitik Pertanyaan (SQLite bawaan Python).

Mencatat interaksi pengguna tanpa menyimpan nomor telepon / identitas mentah
(session_id disamarkan dengan hash SHA-256) untuk membantu pihak sekolah memantau:
- Pertanyaan paling populer.
- Pertanyaan yang belum terjawab (bahan evaluasi dokumen untuk staf TU).
- Efektivitas cache dan rata-rata waktu respons.
"""

import hashlib
import json
import logging
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def hash_session_id(session_id: Optional[str]) -> Optional[str]:
    """Menyamarkan session_id / nomor WA dengan hash pendek demi privasi log."""
    if not session_id:
        return None
    return hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:12]


class AnalyticsStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            with conn:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS chat_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        created_at TEXT NOT NULL,
                        channel TEXT NOT NULL,
                        session_hash TEXT,
                        question TEXT NOT NULL,
                        standalone_question TEXT NOT NULL,
                        answer_preview TEXT NOT NULL,
                        top_similarity REAL,
                        matched_context INTEGER NOT NULL,
                        cached INTEGER NOT NULL,
                        fallback_triggered INTEGER NOT NULL,
                        latency_ms INTEGER NOT NULL,
                        sources_json TEXT NOT NULL
                    );
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_chat_logs_created_at ON chat_logs(created_at);"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_chat_logs_fallback ON chat_logs(fallback_triggered);"
                )
        logger.info("Database analitik SQLite siap di '%s'.", self.db_path)

    def log_interaction(
        self,
        *,
        channel: str,
        session_id: Optional[str],
        question: str,
        standalone_question: str,
        answer: str,
        top_similarity: Optional[float],
        matched_context: bool,
        cached: bool,
        fallback_triggered: bool,
        latency_ms: int,
        sources: List[str],
    ) -> None:
        """Menyimpan satu baris log percakapan ke SQLite."""
        try:
            now_iso = datetime.now(timezone.utc).isoformat()
            answer_preview = answer[:300].replace("\n", " ").strip()
            with closing(self._connect()) as conn:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO chat_logs (
                            created_at, channel, session_hash, question, standalone_question,
                            answer_preview, top_similarity, matched_context, cached,
                            fallback_triggered, latency_ms, sources_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            now_iso,
                            channel,
                            hash_session_id(session_id),
                            question,
                            standalone_question,
                            answer_preview,
                            top_similarity,
                            1 if matched_context else 0,
                            1 if cached else 0,
                            1 if fallback_triggered else 0,
                            latency_ms,
                            json.dumps(sources, ensure_ascii=False),
                        ),
                    )
        except Exception as exc:
            logger.error("Gagal menulis log analitik ke SQLite: %s", exc)

    def get_summary(
        self, recent_limit: int = 15, unanswered_limit: int = 15
    ) -> Dict[str, Any]:
        """Menghasilkan ringkasan statistik untuk endpoint GET /api/admin/analytics."""
        with closing(self._connect()) as conn:
            stats = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_queries,
                    SUM(CASE WHEN fallback_triggered = 0 THEN 1 ELSE 0 END) AS answered_queries,
                    SUM(CASE WHEN fallback_triggered = 1 THEN 1 ELSE 0 END) AS unanswered_queries,
                    SUM(CASE WHEN cached = 1 THEN 1 ELSE 0 END) AS cache_hits,
                    AVG(latency_ms) AS avg_latency_ms
                FROM chat_logs
                """
            ).fetchone()

            total = int(stats["total_queries"] or 0)
            answered = int(stats["answered_queries"] or 0)
            unanswered = int(stats["unanswered_queries"] or 0)
            cache_hits = int(stats["cache_hits"] or 0)
            avg_latency = round(float(stats["avg_latency_ms"] or 0.0), 1)
            cache_hit_rate = round((cache_hits / total) * 100.0, 1) if total > 0 else 0.0

            channel_rows = conn.execute(
                "SELECT channel, COUNT(*) AS total FROM chat_logs GROUP BY channel"
            ).fetchall()
            by_channel = {row["channel"]: int(row["total"]) for row in channel_rows}

            top_q_rows = conn.execute(
                """
                SELECT LOWER(TRIM(question)) AS normalized_q, MAX(question) AS sample_question, COUNT(*) AS count
                FROM chat_logs
                GROUP BY normalized_q
                ORDER BY count DESC
                LIMIT 10
                """
            ).fetchall()
            top_questions = [
                {"question": row["sample_question"], "count": int(row["count"])}
                for row in top_q_rows
            ]

            unanswered_rows = conn.execute(
                """
                SELECT created_at, channel, question, standalone_question, top_similarity
                FROM chat_logs
                WHERE fallback_triggered = 1
                ORDER BY id DESC
                LIMIT ?
                """,
                (unanswered_limit,),
            ).fetchall()
            recent_unanswered = [
                {
                    "created_at": row["created_at"],
                    "channel": row["channel"],
                    "question": row["question"],
                    "standalone_question": row["standalone_question"],
                    "top_similarity": row["top_similarity"],
                }
                for row in unanswered_rows
            ]

            recent_rows = conn.execute(
                """
                SELECT created_at, channel, session_hash, question, standalone_question,
                       top_similarity, cached, fallback_triggered, latency_ms, sources_json
                FROM chat_logs
                ORDER BY id DESC
                LIMIT ?
                """,
                (recent_limit,),
            ).fetchall()
            recent_logs = [
                {
                    "created_at": row["created_at"],
                    "channel": row["channel"],
                    "session_hash": row["session_hash"],
                    "question": row["question"],
                    "standalone_question": row["standalone_question"],
                    "top_similarity": row["top_similarity"],
                    "cached": bool(row["cached"]),
                    "fallback_triggered": bool(row["fallback_triggered"]),
                    "latency_ms": int(row["latency_ms"]),
                    "sources": json.loads(row["sources_json"]),
                }
                for row in recent_rows
            ]

        return {
            "total_queries": total,
            "answered_queries": answered,
            "unanswered_queries": unanswered,
            "cache_hits": cache_hits,
            "cache_hit_rate_pct": cache_hit_rate,
            "avg_latency_ms": avg_latency,
            "by_channel": by_channel,
            "top_questions": top_questions,
            "recent_unanswered": recent_unanswered,
            "recent_logs": recent_logs,
        }
