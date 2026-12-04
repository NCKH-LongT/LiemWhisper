"""Verification tests for the Hugging Face Docker Space FastAPI application."""
import importlib.util
import sys
from pathlib import Path

from fastapi.testclient import TestClient

HF_APP_PATH = Path(__file__).resolve().parents[2] / "tool" / "deploy_hf_docker" / "app.py"


def _load_hf_app():
    spec = importlib.util.spec_from_file_location("hf_docker_app", HF_APP_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["hf_docker_app"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_hf_docker_health_and_process_text(monkeypatch):
    mod = _load_hf_app()
    client = TestClient(mod.app)

    # /health
    h = client.get("/health")
    assert h.status_code == 200
    h_data = h.json()
    assert h_data["status"] == "ok"
    assert h_data["taxonomy_terms"] >= 200

    # / page renders HTML
    page = client.get("/")
    assert page.status_code == 200
    assert "LiemWhisper Live STT" in page.text

    # /api/process_text with Zero-Alias toggle and Curated Alias mode
    res_alias = client.post(
        "/api/process_text",
        json={"text": "Chỉ số code code gray đo lường tỷ lệ câu lệnh.", "zero_alias": False},
    )
    assert res_alias.status_code == 200
    assert "Code Coverage" in res_alias.json()["revised_transcript"]

    res_zero = client.post(
        "/api/process_text",
        json={"text": "QA cần kiểm tra race condition khi nhiều luồng gửi đồng thời.", "zero_alias": True},
    )
    assert res_zero.status_code == 200
    assert "Race Condition" in res_zero.json()["revised_transcript"]

    # /api/transcribe with mocked shared WhisperModel
    class FakeSeg:
        text = "Hệ thống áp dụng bao đa ri để kiểm thử giá trị biên."

    class FakeWhisper:
        def transcribe(self, audio_path, language="vi", beam_size=5, vad_filter=False):
            return [FakeSeg()], None

    monkeypatch.setattr(mod, "get_whisper_model", lambda: FakeWhisper())
    tr = client.post(
        "/api/transcribe",
        data={"zero_alias": "false", "use_acoustic": "false"},
        files={"file": ("sample.wav", b"RIFF" + b"\x00" * 200, "audio/wav")},
    )
    assert tr.status_code == 200
    tr_data = tr.json()
    assert "Boundary Value Analysis" in tr_data["revised_transcript"]


def test_hf_docker_rejects_oversize_audio_upload_413(monkeypatch):
    monkeypatch.setenv("MAX_AUDIO_UPLOAD_BYTES", "256")
    mod = _load_hf_app()
    mod.reset_rate_limiter()
    client = TestClient(mod.app)

    assert mod.MAX_AUDIO_UPLOAD_BYTES == 256
    oversize_payload = b"RIFF" + b"\x00" * 300
    res = client.post(
        "/api/transcribe",
        data={"zero_alias": "false", "use_acoustic": "false"},
        files={"file": ("huge.wav", oversize_payload, "audio/wav")},
    )
    assert res.status_code == 413
    assert "256" in res.json()["detail"]


def test_hf_docker_rate_limiter_per_ip_sliding_window(monkeypatch):
    monkeypatch.setenv("HF_RATE_LIMIT_PER_MIN", "2")
    mod = _load_hf_app()
    mod.reset_rate_limiter()
    client = TestClient(mod.app)

    fake_now = [1000.0]
    monkeypatch.setattr(mod.time, "monotonic", lambda: fake_now[0])

    # First two requests from IP A pass
    for _ in range(2):
        r = client.post(
            "/api/process_text",
            headers={"X-Forwarded-For": "198.51.100.10"},
            json={"text": "Kiểm tra Unit Testing.", "zero_alias": False},
        )
        assert r.status_code == 200

    # Third request within 60s from IP A is rejected with HTTP 429
    r_blocked = client.post(
        "/api/process_text",
        headers={"X-Forwarded-For": "198.51.100.10"},
        json={"text": "Kiểm tra Unit Testing.", "zero_alias": False},
    )
    assert r_blocked.status_code == 429

    # Independent IP B is unaffected
    r_other_ip = client.post(
        "/api/process_text",
        headers={"X-Forwarded-For": "198.51.100.11"},
        json={"text": "Kiểm tra Unit Testing.", "zero_alias": False},
    )
    assert r_other_ip.status_code == 200

    # Health check stays exempt from rate limit
    assert client.get("/health", headers={"X-Forwarded-For": "198.51.100.10"}).status_code == 200

    # After 60.1s sliding window expires, IP A can call again
    fake_now[0] += 60.1
    r_recovered = client.post(
        "/api/process_text",
        headers={"X-Forwarded-For": "198.51.100.10"},
        json={"text": "Kiểm tra Unit Testing.", "zero_alias": False},
    )
    assert r_recovered.status_code == 200
