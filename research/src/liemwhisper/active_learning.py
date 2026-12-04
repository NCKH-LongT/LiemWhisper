"""
Human-in-the-Loop Active Learning Queue
=======================================
Captures uncertain LiemWhisper candidate spans (``decision_score`` within
``[low_conf, high_conf]``, default ``[0.35, 0.65]``) into a SQLite-WAL review
queue, surfaces the most ambiguous spans (nearest ``0.50``) to annotators via
``annotation_app.py``, and exports verified human resolutions to JSONL for
continuous EvidenceRanker retraining and glossary growth.
"""

import json
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _span_attr(span: Any, key: str, default: Any = None) -> Any:
    if isinstance(span, dict):
        return span.get(key, default)
    return getattr(span, key, default)


def extract_uncertain_spans(
    result: Dict[str, Any],
    low_conf: float = 0.35,
    high_conf: float = 0.65,
) -> List[Dict[str, Any]]:
    """Extracts uncertain non-exact candidate spans (CandidateSpan or dict) from inference output."""
    if not isinstance(result, dict):
        return []
    spans = result.get("all_evaluated_spans") or []
    uncertain: List[Dict[str, Any]] = []
    for sp in spans:
        cand = _span_attr(sp, "candidate_term")
        if not cand:
            continue
        method = str(_span_attr(sp, "method", "none") or "none")
        lex = float(_span_attr(sp, "lexical_sim", 0.0) or 0.0)
        if method == "Exact_Match" or lex >= 0.99:
            continue
        score = float(_span_attr(sp, "decision_score", 0.0) or 0.0)
        if low_conf <= score <= high_conf:
            uncertain.append({
                "span_text": str(_span_attr(sp, "span_text", "")),
                "candidate_term": str(cand),
                "category": str(_span_attr(sp, "category", "Unassigned")),
                "decision_score": round(score, 4),
                "lexical_sim": round(lex, 4),
                "phonetic_sim": round(float(_span_attr(sp, "phonetic_sim", 0.0) or 0.0), 4),
                "context_sim": round(float(_span_attr(sp, "context_sim", 0.0) or 0.0), 4),
                "acoustic_delta": round(float(_span_attr(sp, "acoustic_delta", 0.0) or 0.0), 4),
                "method": method,
            })
    return uncertain


class ActiveLearningQueue:
    """Thread-safe SQLite-WAL queue for uncertain prediction review and JSONL export."""

    def __init__(
        self,
        db_path: str,
        export_jsonl_path: str,
        low_conf: float = 0.35,
        high_conf: float = 0.65,
    ):
        self.db_path = os.path.abspath(db_path)
        self.export_jsonl_path = os.path.abspath(export_jsonl_path)
        self.low_conf = float(low_conf)
        self.high_conf = float(high_conf)
        self._lock = threading.Lock()

        for p in (self.db_path, self.export_jsonl_path):
            parent = os.path.dirname(p)
            if parent:
                os.makedirs(parent, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS review_items (
                        item_id TEXT PRIMARY KEY,
                        source TEXT NOT NULL,
                        transcript TEXT NOT NULL,
                        revised_transcript TEXT,
                        span_text TEXT NOT NULL,
                        candidate_term TEXT NOT NULL,
                        category TEXT,
                        decision_score REAL NOT NULL,
                        lexical_sim REAL,
                        phonetic_sim REAL,
                        context_sim REAL,
                        acoustic_delta REAL,
                        method TEXT,
                        status TEXT NOT NULL DEFAULT 'pending',
                        final_term TEXT,
                        reviewer_notes TEXT,
                        created_at TEXT NOT NULL,
                        resolved_at TEXT
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_review_pending_unique
                    ON review_items (transcript, span_text, candidate_term)
                    WHERE status = 'pending'
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def enqueue_from_result(self, result: Dict[str, Any], source: str = "web_demo") -> int:
        """Enqueues uncertain spans from an inference response, deduplicating pending items."""
        uncertain = extract_uncertain_spans(result, self.low_conf, self.high_conf)
        if not uncertain:
            return 0

        transcript = str(
            result.get("original_transcript")
            or result.get("raw_asr_transcript")
            or result.get("raw_asr")
            or ""
        ).strip()
        revised = str(result.get("revised_transcript") or result.get("revised_text") or "").strip()
        if not transcript:
            return 0

        now = _utc_now_iso()
        added = 0
        with self._lock:
            conn = self._connect()
            try:
                for sp in uncertain:
                    cur = conn.execute(
                        """
                        INSERT OR IGNORE INTO review_items (
                            item_id, source, transcript, revised_transcript, span_text,
                            candidate_term, category, decision_score, lexical_sim,
                            phonetic_sim, context_sim, acoustic_delta, method,
                            status, created_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                        """,
                        (
                            uuid.uuid4().hex,
                            source,
                            transcript,
                            revised,
                            sp["span_text"],
                            sp["candidate_term"],
                            sp["category"],
                            sp["decision_score"],
                            sp["lexical_sim"],
                            sp["phonetic_sim"],
                            sp["context_sim"],
                            sp["acoustic_delta"],
                            sp["method"],
                            now,
                        ),
                    )
                    if cur.rowcount > 0:
                        added += 1
                conn.commit()
            finally:
                conn.close()
        return added

    def get_review_queue(self, status: str = "pending", limit: int = 50) -> List[Dict[str, Any]]:
        safe_limit = max(1, min(500, int(limit)))
        with self._lock:
            conn = self._connect()
            try:
                if status == "pending":
                    rows = conn.execute(
                        """
                        SELECT * FROM review_items
                        WHERE status = 'pending'
                        ORDER BY ABS(decision_score - 0.50) ASC, created_at ASC
                        LIMIT ?
                        """,
                        (safe_limit,),
                    ).fetchall()
                elif status == "all":
                    rows = conn.execute(
                        "SELECT * FROM review_items ORDER BY created_at DESC LIMIT ?",
                        (safe_limit,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT * FROM review_items
                        WHERE status = ?
                        ORDER BY COALESCE(resolved_at, created_at) DESC
                        LIMIT ?
                        """,
                        (status, safe_limit),
                    ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def resolve_item(
        self,
        item_id: str,
        action: str,
        final_term: Optional[str] = None,
        notes: str = "",
    ) -> Dict[str, Any]:
        """Resolves a review item (approve|reject|edit) and appends a verified JSONL sample."""
        act = (action or "").strip().lower()
        status_map = {"approve": "approved", "reject": "rejected", "edit": "edited"}
        if act not in status_map:
            raise ValueError(f"Unsupported action '{action}'. Must be 'approve', 'reject', or 'edit'.")

        cleaned_final = (final_term or "").strip()
        if act == "edit" and not cleaned_final:
            raise ValueError("Action 'edit' requires a non-empty 'final_term'.")

        now = _utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT * FROM review_items WHERE item_id = ?", (item_id,)).fetchone()
                if row is None:
                    raise KeyError(f"Review item '{item_id}' not found.")

                item = dict(row)
                if act == "approve":
                    resolved_final = cleaned_final or item["candidate_term"]
                    label = 1
                elif act == "reject":
                    resolved_final = ""
                    label = 0
                else:
                    resolved_final = cleaned_final
                    label = 1

                new_status = status_map[act]
                conn.execute(
                    """
                    UPDATE review_items
                    SET status = ?, final_term = ?, reviewer_notes = ?, resolved_at = ?
                    WHERE item_id = ?
                    """,
                    (new_status, resolved_final, notes or "", now, item_id),
                )
                conn.commit()
                updated = conn.execute("SELECT * FROM review_items WHERE item_id = ?", (item_id,)).fetchone()
                updated_dict = dict(updated)
            finally:
                conn.close()

            export_record = {
                "item_id": updated_dict["item_id"],
                "action": act,
                "status": updated_dict["status"],
                "transcript": updated_dict["transcript"],
                "revised_transcript": updated_dict["revised_transcript"],
                "span_text": updated_dict["span_text"],
                "candidate_term": updated_dict["candidate_term"],
                "final_term": updated_dict["final_term"],
                "category": updated_dict["category"],
                "decision_score": updated_dict["decision_score"],
                "lexical_sim": updated_dict["lexical_sim"],
                "phonetic_sim": updated_dict["phonetic_sim"],
                "context_sim": updated_dict["context_sim"],
                "acoustic_delta": updated_dict["acoustic_delta"],
                "method": updated_dict["method"],
                "label": label,
                "reviewer_notes": updated_dict["reviewer_notes"],
                "resolved_at": updated_dict["resolved_at"],
            }
            with open(self.export_jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(export_record, ensure_ascii=False) + "\n")

        return updated_dict
