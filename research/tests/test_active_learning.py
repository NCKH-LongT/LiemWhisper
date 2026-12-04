"""Tests for ActiveLearningQueue (SQLite WAL + JSONL) and annotation_app / web_demo integration."""

import json
import os
import sys

import pytest
from fastapi.testclient import TestClient

src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from liemwhisper.active_learning import ActiveLearningQueue, extract_uncertain_spans
from liemwhisper.candidate_ranking import CandidateSpan


def test_extract_uncertain_spans_and_queue_lifecycle(tmp_path):
    db_path = tmp_path / "al.db"
    jsonl_path = tmp_path / "verified.jsonl"
    queue = ActiveLearningQueue(str(db_path), str(jsonl_path), low_conf=0.35, high_conf=0.65)

    fake_result = {
        "original_transcript": "ta chạy tét cây và kiểm tra bao đa ri",
        "revised_transcript": "ta chạy Test Case và kiểm tra Boundary Value Analysis",
        "all_evaluated_spans": [
            # In range [0.35, 0.65], closer to 0.50 -> second in order
            CandidateSpan(2, 4, "tét cây", "Test Case", "Test Management", 0.55, 0.85, 0.25, 0.0, 0.2, 0.54, True, "Phonetic_Alias"),
            # Exact match -> must be excluded
            CandidateSpan(0, 1, "Exact", "Bug Report", "Defect Management", 1.0, 1.0, 0.2, 0.0, 1.0, 0.50, True, "Exact_Match"),
            # Too high -> excluded
            CandidateSpan(5, 8, "bao đa ri", "Boundary Value Analysis", "Testing Techniques", 0.4, 0.95, 0.3, 0.0, 0.4, 0.88, True, "Phonetic_Alias"),
            # Too low -> excluded
            CandidateSpan(1, 2, "chạy", "Smoke Testing", "Testing Levels", 0.2, 0.3, 0.05, 0.0, 0.05, 0.20, False, "Zero_Shot_G2P_Phonetic"),
            # Dict span nearest 0.50 -> first in queue order!
            {
                "span_text": "kiểm tra",
                "candidate_term": "Sanity Testing",
                "category": "Testing Levels and Types",
                "decision_score": 0.49,
                "lexical_sim": 0.45,
                "phonetic_sim": 0.62,
                "context_sim": 0.15,
                "acoustic_delta": 0.0,
                "method": "Zero_Shot_G2P_Phonetic",
            },
        ],
    }

    uncertain = extract_uncertain_spans(fake_result)
    assert len(uncertain) == 2

    added_1 = queue.enqueue_from_result(fake_result, source="unit_test")
    assert added_1 == 2

    # Deduplication on identical pending (transcript, span_text, candidate_term)
    added_2 = queue.enqueue_from_result(fake_result, source="unit_test")
    assert added_2 == 0

    pending = queue.get_review_queue(status="pending", limit=10)
    assert len(pending) == 2
    assert pending[0]["candidate_term"] == "Sanity Testing"
    assert pending[1]["candidate_term"] == "Test Case"

    # Approve first item
    r1 = queue.resolve_item(pending[0]["item_id"], action="approve", notes="Confirmed by reviewer")
    assert r1["status"] == "approved"
    assert r1["final_term"] == "Sanity Testing"

    # Edit without final_term must raise ValueError
    with pytest.raises(ValueError):
        queue.resolve_item(pending[1]["item_id"], action="edit", final_term="")

    # Edit second item cleanly
    r2 = queue.resolve_item(pending[1]["item_id"], action="edit", final_term="Test Case")
    assert r2["status"] == "edited"
    assert r2["final_term"] == "Test Case"

    # Reject a freshly enqueued item
    added_3 = queue.enqueue_from_result(
        {
            "original_transcript": "câu mới hoàn toàn",
            "revised_transcript": "câu mới hoàn toàn",
            "all_evaluated_spans": [
                {
                    "span_text": "mới",
                    "candidate_term": "Risk",
                    "category": "Test Management",
                    "decision_score": 0.42,
                    "lexical_sim": 0.4,
                    "phonetic_sim": 0.55,
                    "context_sim": 0.1,
                    "acoustic_delta": 0.0,
                    "method": "Zero_Shot_G2P_Phonetic",
                }
            ],
        }
    )
    assert added_3 == 1
    p_after = queue.get_review_queue(status="pending")
    assert len(p_after) == 1
    r3 = queue.resolve_item(p_after[0]["item_id"], action="reject")
    assert r3["status"] == "rejected"
    assert r3["final_term"] == ""

    # Verify unknown item and invalid action errors
    with pytest.raises(KeyError):
        queue.resolve_item("does-not-exist", action="approve")
    with pytest.raises(ValueError):
        queue.resolve_item(p_after[0]["item_id"], action="unknown_op")

    # Verify JSONL export
    lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    parsed = [json.loads(ln) for ln in lines]
    assert [p["action"] for p in parsed] == ["approve", "edit", "reject"]
    assert [p["label"] for p in parsed] == [1, 1, 0]


def test_annotation_app_active_learning_endpoints_and_web_demo_enqueue(tmp_path, monkeypatch):
    al_db = str(tmp_path / "shared_al.db")
    al_jsonl = str(tmp_path / "shared_al.jsonl")
    monkeypatch.setenv("LIEM_ACTIVE_LEARNING_DB", al_db)
    monkeypatch.setenv("LIEM_ACTIVE_LEARNING_JSONL", al_jsonl)
    monkeypatch.setenv("LIEM_SKIP_WHISPER_INIT", "1")
    monkeypatch.setenv("LIEM_JOBS_DB", str(tmp_path / "shared_jobs.db"))

    from liemwhisper import annotation_app, web_demo

    shared_al = ActiveLearningQueue(al_db, al_jsonl)
    monkeypatch.setattr(annotation_app, "active_learning_queue", shared_al)
    monkeypatch.setattr(web_demo, "active_learning_queue", shared_al)

    shared_al.enqueue_from_result(
        {
            "original_transcript": "kiểm tra tét cây và rì pọt",
            "revised_transcript": "kiểm tra Test Case và rì pọt",
            "all_evaluated_spans": [
                {
                    "span_text": "tét cây",
                    "candidate_term": "Test Case",
                    "category": "Test Management",
                    "decision_score": 0.48,
                    "lexical_sim": 0.45,
                    "phonetic_sim": 0.80,
                    "context_sim": 0.2,
                    "acoustic_delta": 0.0,
                    "method": "Phonetic_Alias",
                }
            ],
        },
        source="web_demo",
    )

    ann_client = TestClient(annotation_app.app)
    q_resp = ann_client.get("/api/active_learning/queue?status=pending&limit=20")
    assert q_resp.status_code == 200
    items = q_resp.json()["items"]
    assert len(items) == 1
    item_id = items[0]["item_id"]

    res_ok = ann_client.post(
        "/api/active_learning/resolve",
        json={"item_id": item_id, "action": "approve", "notes": "looks good"},
    )
    assert res_ok.status_code == 200
    assert res_ok.json()["item"]["status"] == "approved"

    res_missing = ann_client.post(
        "/api/active_learning/resolve",
        json={"item_id": "missing_id", "action": "approve"},
    )
    assert res_missing.status_code == 404

    res_bad = ann_client.post(
        "/api/active_learning/resolve",
        json={"item_id": item_id, "action": "invalid_action"},
    )
    assert res_bad.status_code == 400

    # Verify web_demo /api/process_text also calls _safe_enqueue_active_learning smoothly
    web_client = TestClient(web_demo.app)
    txt_resp = web_client.post(
        "/api/process_text",
        json={"text": "Áp dụng borrowing value analysis trong kiểm thử hộp đen.", "engine": "proposal"},
    )
    assert txt_resp.status_code == 200
    assert "Boundary Value Analysis" in txt_resp.json()["revised_transcript"]

    # Clean up web_demo job_queue executor cleanly
    web_demo.job_queue.shutdown(wait=True)
