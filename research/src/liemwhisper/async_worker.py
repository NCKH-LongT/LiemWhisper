"""
SQLite-WAL Asynchronous Inference Queue
=======================================
Non-blocking job queue for LiemWhisper ASR & post-processing workloads using a
SQLite WAL backing store and a bounded ``ThreadPoolExecutor`` so heavy GPU/CPU
inference requests return ``202 Accepted`` immediately with pollable status.
"""

import json
import os
import sqlite3
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class AsyncInferenceQueue:
    """Thread-safe, SQLite-WAL persistent job queue for async text/audio inference."""

    def __init__(
        self,
        db_path: str,
        text_handler: Optional[Callable[[str, str], Dict[str, Any]]] = None,
        audio_handler: Optional[Callable[[str, str], Dict[str, Any]]] = None,
        max_workers: Optional[int] = None,
        on_complete: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ):
        self.db_path = os.path.abspath(db_path)
        db_dir = os.path.dirname(self.db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)

        self.text_handler = text_handler
        self.audio_handler = audio_handler
        self.on_complete = on_complete

        if max_workers is None:
            env_w = os.getenv("LIEM_MAX_WORKERS", "1")
            try:
                max_workers = int(env_w)
            except ValueError:
                max_workers = 1
        self.max_workers = max(1, int(max_workers))

        self._db_lock = threading.Lock()
        self._futures_lock = threading.Lock()
        self._futures: Dict[str, Future] = {}
        self._executor = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="liem-worker")
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._db_lock:
            conn = self._connect()
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS jobs (
                        job_id TEXT PRIMARY KEY,
                        job_type TEXT NOT NULL,
                        status TEXT NOT NULL,
                        engine TEXT NOT NULL,
                        input_preview TEXT,
                        result_json TEXT,
                        error TEXT,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        completed_at TEXT
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_jobs_created_at ON jobs (created_at DESC)"
                )
                conn.commit()
            finally:
                conn.close()

    def _insert_job(self, job_id: str, job_type: str, engine: str, input_preview: str) -> None:
        now = _utc_now_iso()
        with self._db_lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO jobs (job_id, job_type, status, engine, input_preview, created_at, updated_at)
                    VALUES (?, ?, 'pending', ?, ?, ?, ?)
                    """,
                    (job_id, job_type, engine, input_preview, now, now),
                )
                conn.commit()
            finally:
                conn.close()

    def _update_job(
        self,
        job_id: str,
        status: str,
        result: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> None:
        now = _utc_now_iso()
        completed_at = now if status in ("completed", "failed") else None
        result_json = json.dumps(result, ensure_ascii=False, default=str) if result is not None else None
        with self._db_lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = ?,
                        result_json = COALESCE(?, result_json),
                        error = ?,
                        updated_at = ?,
                        completed_at = COALESCE(?, completed_at)
                    WHERE job_id = ?
                    """,
                    (status, result_json, error, now, completed_at, job_id),
                )
                conn.commit()
            finally:
                conn.close()

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        raw_res = d.pop("result_json", None)
        if raw_res:
            try:
                d["result"] = json.loads(raw_res)
            except Exception:
                d["result"] = raw_res
        else:
            d["result"] = None
        return d

    def _run_text_worker(self, job_id: str, text: str, engine: str) -> None:
        self._update_job(job_id, "running")
        try:
            if self.text_handler is None:
                raise RuntimeError("No text_handler configured on AsyncInferenceQueue")
            res = self.text_handler(text, engine)
            if self.on_complete is not None:
                try:
                    self.on_complete("text", res)
                except Exception:
                    pass
            self._update_job(job_id, "completed", result=res)
        except Exception as exc:
            self._update_job(job_id, "failed", error=f"{type(exc).__name__}: {exc}")

    def _run_audio_worker(
        self,
        job_id: str,
        audio_path: str,
        engine: str,
        cleanup_paths: Sequence[str],
        delete_audio_after: bool,
    ) -> None:
        self._update_job(job_id, "running")
        try:
            if self.audio_handler is None:
                raise RuntimeError("No audio_handler configured on AsyncInferenceQueue")
            res = self.audio_handler(audio_path, engine)
            if self.on_complete is not None:
                try:
                    self.on_complete("audio", res)
                except Exception:
                    pass
            self._update_job(job_id, "completed", result=res)
        except Exception as exc:
            self._update_job(job_id, "failed", error=f"{type(exc).__name__}: {exc}")
        finally:
            targets = list(cleanup_paths or [])
            if delete_audio_after and audio_path not in targets:
                targets.append(audio_path)
            for p in targets:
                if p and os.path.exists(p):
                    try:
                        os.unlink(p)
                    except OSError:
                        pass

    def submit_text_job(self, text: str, engine: str = "proposal") -> str:
        job_id = uuid.uuid4().hex
        preview = (text or "")[:120]
        self._insert_job(job_id, "text", engine, preview)
        fut = self._executor.submit(self._run_text_worker, job_id, text, engine)
        with self._futures_lock:
            self._futures[job_id] = fut
        return job_id

    def submit_audio_job(
        self,
        audio_path: str,
        engine: str = "proposal",
        cleanup_paths: Optional[Sequence[str]] = None,
        delete_audio_after: bool = True,
    ) -> str:
        job_id = uuid.uuid4().hex
        preview = os.path.basename(audio_path or "")
        self._insert_job(job_id, "audio", engine, preview)
        fut = self._executor.submit(
            self._run_audio_worker,
            job_id,
            audio_path,
            engine,
            list(cleanup_paths or []),
            delete_audio_after,
        )
        with self._futures_lock:
            self._futures[job_id] = fut
        return job_id

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._db_lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
                return self._row_to_dict(row) if row is not None else None
            finally:
                conn.close()

    def list_jobs(self, limit: int = 50, status: Optional[str] = None) -> List[Dict[str, Any]]:
        safe_limit = max(1, min(500, int(limit)))
        with self._db_lock:
            conn = self._connect()
            try:
                if status:
                    rows = conn.execute(
                        "SELECT * FROM jobs WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                        (status, safe_limit),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
                        (safe_limit,),
                    ).fetchall()
                return [self._row_to_dict(r) for r in rows]
            finally:
                conn.close()

    def wait_for_job(self, job_id: str, timeout: Optional[float] = 10.0) -> Optional[Dict[str, Any]]:
        with self._futures_lock:
            fut = self._futures.get(job_id)
        if fut is not None:
            fut.result(timeout=timeout)
        return self.get_job(job_id)

    def shutdown(self, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)
