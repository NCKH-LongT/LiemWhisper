"""Tests for AsyncInferenceQueue (SQLite WAL) and FastAPI /api/v2/jobs/* + /api/health endpoints."""

import os
import sys

import pytest
from fastapi.testclient import TestClient

src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from liemwhisper.active_learning import ActiveLearningQueue
from liemwhisper.async_worker import AsyncInferenceQueue


def test_async_queue_text_audio_cleanup_and_persistence(tmp_path):
    db_path = tmp_path / "jobs.db"

    def text_fn(text, engine):
        if text == "TRIGGER_ERROR":
            raise ValueError("synthetic failure")
        return {"revised_transcript": text.upper(), "engine": engine}

    def audio_fn(audio_path, engine):
        assert os.path.exists(audio_path)
        if audio_path.endswith("fail.wav"):
            raise RuntimeError("audio failure")
        return {"raw_asr": "ok", "engine": engine}

    q = AsyncInferenceQueue(db_path=str(db_path), text_handler=text_fn, audio_handler=audio_fn, max_workers=1)
    try:
        j_ok = q.submit_text_job("tét cây", engine="proposal")
        rec_ok = q.wait_for_job(j_ok, timeout=5.0)
        assert rec_ok is not None
        assert rec_ok["status"] == "completed"
        assert rec_ok["result"]["revised_transcript"] == "TÉT CÂY"

        j_fail = q.submit_text_job("TRIGGER_ERROR", engine="proposal")
        rec_fail = q.wait_for_job(j_fail, timeout=5.0)
        assert rec_fail is not None
        assert rec_fail["status"] == "failed"
        assert "synthetic failure" in (rec_fail["error"] or "")

        tmp_ok = tmp_path / "ok.wav"
        tmp_ok.write_bytes(b"RIFF")
        j_aud_ok = q.submit_audio_job(str(tmp_ok), engine="proposal", delete_audio_after=True)
        rec_aud_ok = q.wait_for_job(j_aud_ok, timeout=5.0)
        assert rec_aud_ok["status"] == "completed"
        assert not tmp_ok.exists()

        tmp_fail = tmp_path / "fail.wav"
        tmp_fail.write_bytes(b"RIFF")
        j_aud_fail = q.submit_audio_job(str(tmp_fail), engine="proposal", delete_audio_after=True)
        rec_aud_fail = q.wait_for_job(j_aud_fail, timeout=5.0)
        assert rec_aud_fail["status"] == "failed"
        assert not tmp_fail.exists()
    finally:
        q.shutdown(wait=True)

    # Persistence across fresh reconnect
    q2 = AsyncInferenceQueue(db_path=str(db_path), text_handler=text_fn, max_workers=1)
    try:
        persisted = q2.get_job(j_ok)
        assert persisted is not None
        assert persisted["status"] == "completed"
        assert persisted["result"]["revised_transcript"] == "TÉT CÂY"
        assert len(q2.list_jobs(limit=10)) == 4
    finally:
        q2.shutdown(wait=True)


def test_web_demo_v2_endpoints_and_health(tmp_path, monkeypatch):
    monkeypatch.setenv("LIEM_SKIP_WHISPER_INIT", "1")
    monkeypatch.setenv("LIEM_JOBS_DB", str(tmp_path / "web_jobs.db"))
    monkeypatch.setenv("LIEM_ACTIVE_LEARNING_DB", str(tmp_path / "web_al.db"))
    monkeypatch.setenv("LIEM_ACTIVE_LEARNING_JSONL", str(tmp_path / "web_al.jsonl"))

    from liemwhisper import web_demo

    al_queue = ActiveLearningQueue(
        str(tmp_path / "web_al.db"),
        str(tmp_path / "web_al.jsonl"),
    )
    monkeypatch.setattr(web_demo, "active_learning_queue", al_queue)

    temp_jobs = AsyncInferenceQueue(
        db_path=str(tmp_path / "web_jobs.db"),
        text_handler=lambda txt, eng: web_demo._execute_text_inference(txt, eng, source="async_text"),
        audio_handler=lambda p, eng: web_demo._execute_audio_inference(p, eng, source="async_audio"),
        max_workers=1,
    )
    orig_jobs = web_demo.job_queue
    orig_jobs.shutdown(wait=True)
    monkeypatch.setattr(web_demo, "job_queue", temp_jobs)

    try:
        client = TestClient(web_demo.app)

        health = client.get("/api/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["status"] == "ok"
        assert hdata["taxonomy_categories"] == 8

        sub = client.post(
            "/api/v2/jobs/text",
            json={"text": "Cần kiểm tra Boundary Value Analysis và tét cây cho hệ thống.", "engine": "proposal"},
        )
        assert sub.status_code == 202
        sdata = sub.json()
        job_id = sdata["job_id"]
        assert sdata["poll_url"] == f"/api/v2/jobs/{job_id}"

        temp_jobs.wait_for_job(job_id, timeout=10.0)

        polled = client.get(f"/api/v2/jobs/{job_id}")
        assert polled.status_code == 200
        pdata = polled.json()
        assert pdata["status"] == "completed"
        assert "Test Case" in pdata["result"]["revised_transcript"]

        listed = client.get("/api/v2/jobs")
        assert listed.status_code == 200
        assert any(j["job_id"] == job_id for j in listed.json()["jobs"])

        missing = client.get("/api/v2/jobs/nonexistent_job_id")
        assert missing.status_code == 404
    finally:
        temp_jobs.shutdown(wait=True)
