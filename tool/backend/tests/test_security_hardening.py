"""Security hardening tests for default-secret rejection, OAuth aud check, PII scrubbing, path confinement, and streaming ZIP."""
import importlib
import io
import json
import sys
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient


def _load_app(tmp_path, monkeypatch, admin_key_value=None):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    if admin_key_value is None:
        monkeypatch.delenv("ADMIN_API_KEY", raising=False)
    else:
        monkeypatch.setenv("ADMIN_API_KEY", admin_key_value)
    sys.modules.pop("app.main", None)
    main = importlib.import_module("app.main")
    return TestClient(main.app), main


def test_disallowed_default_admin_key_rejected_and_ephemeral_generated(tmp_path, monkeypatch):
    client, main = _load_app(tmp_path, monkeypatch, "liemwhisper-admin-secret-2026")
    assert main.ADMIN_KEY != "liemwhisper-admin-secret-2026"
    assert len(main.ADMIN_KEY) >= 32

    # Disallowed default key must fail both login and direct header auth
    login_res = client.post("/api/v1/auth/admin-login", json={"key": "liemwhisper-admin-secret-2026"})
    assert login_res.status_code == 401
    stats_res = client.get("/api/v1/admin/stats", headers={"x-admin-key": "liemwhisper-admin-secret-2026"})
    assert stats_res.status_code == 403

    # Ephemeral key succeeds
    ok_res = client.post("/api/v1/auth/admin-login", json={"key": main.ADMIN_KEY})
    assert ok_res.status_code == 200
    assert ok_res.json()["token"] != main.ADMIN_KEY


def test_google_id_token_fails_closed_when_client_id_unset(tmp_path, monkeypatch):
    monkeypatch.delenv("GOOGLE_CLIENT_ID", raising=False)
    client, main = _load_app(tmp_path, monkeypatch, "strong-secret-for-test-only-1234")

    class FakeResponse:
        status = 200

        def __init__(self, payload):
            self._body = json.dumps(payload).encode("utf-8")

        def read(self):
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(
        main.urllib.request,
        "urlopen",
        lambda req, timeout=10: FakeResponse({
            "sub": "u-999",
            "email": "student@fpt.edu.vn",
            "aud": "any-client-id.apps.googleusercontent.com",
            "email_verified": True,
        }),
    )
    res = client.post("/api/v1/auth/google", json={"credential": "some-token"})
    assert res.status_code == 503

    import pytest
    with pytest.raises(main.HTTPException) as exc_info:
        main._validate_google_payload({
            "sub": "u-999",
            "email": "student@fpt.edu.vn",
            "aud": "any-client-id.apps.googleusercontent.com",
            "email_verified": True,
        })
    assert exc_info.value.status_code == 503


def test_google_id_token_enforces_audience_matching(tmp_path, monkeypatch):
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "expected-client-id.apps.googleusercontent.com")
    client, main = _load_app(tmp_path, monkeypatch, "strong-secret-for-test-only-1234")

    class FakeResponse:
        status = 200

        def __init__(self, payload):
            self._body = json.dumps(payload).encode("utf-8")

        def read(self):
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(
        main.urllib.request,
        "urlopen",
        lambda req, timeout=10: FakeResponse({
            "sub": "u-123",
            "email": "attacker@gmail.com",
            "aud": "evil-other-client.apps.googleusercontent.com",
            "email_verified": True,
        }),
    )
    res_bad = client.post("/api/v1/auth/google", json={"credential": "foreign-app-token"})
    assert res_bad.status_code == 401

    monkeypatch.setattr(
        main.urllib.request,
        "urlopen",
        lambda req, timeout=10: FakeResponse({
            "sub": "u-123",
            "email": "student@fpt.edu.vn",
            "aud": "expected-client-id.apps.googleusercontent.com",
            "email_verified": True,
        }),
    )
    res_ok = client.post("/api/v1/auth/google", json={"credential": "valid-app-token"})
    assert res_ok.status_code == 200


def test_cors_blocks_arbitrary_vercel_wildcard_unless_configured(tmp_path, monkeypatch):
    monkeypatch.delenv("WEB_PUBLIC_URL", raising=False)
    monkeypatch.delenv("ALLOWED_ORIGIN_REGEX", raising=False)
    client, _ = _load_app(tmp_path, monkeypatch, "strong-secret-for-test-only-1234")

    # Arbitrary *.vercel.app subdomain must NOT be allowed by default
    bad_cors = client.options(
        "/health",
        headers={
            "Origin": "https://evil-phishing-preview.vercel.app",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert bad_cors.headers.get("access-control-allow-origin") is None

    # Configured production domain and localhost continue to work
    good_cors = client.options(
        "/health",
        headers={
            "Origin": "https://liemwhisper.vercel.app",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert good_cors.headers.get("access-control-allow-origin") == "https://liemwhisper.vercel.app"

    # Explicit ALLOWED_ORIGIN_REGEX opt-in works when configured
    monkeypatch.setenv("ALLOWED_ORIGIN_REGEX", r"^https://preview-[a-z0-9]+\.vercel\.app$")
    client2, _ = _load_app(tmp_path / "cors2", monkeypatch, "strong-secret-for-test-only-1234")
    optin_cors = client2.options(
        "/health",
        headers={
            "Origin": "https://preview-abc123.vercel.app",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert optin_cors.headers.get("access-control-allow-origin") == "https://preview-abc123.vercel.app"


def test_export_anonymizes_pii_and_blocks_participant_path_traversal(tmp_path, monkeypatch):
    client, main = _load_app(tmp_path, monkeypatch, "strong-secret-for-test-only-1234")
    admin_headers = {"x-admin-key": "strong-secret-for-test-only-1234"}

    course_id = client.post("/api/v1/admin/courses", headers=admin_headers, json={"title": "PII Audit"}).json()["id"]
    prompts = client.post(
        f"/api/v1/admin/courses/{course_id}/prompts/bulk",
        headers=admin_headers,
        json={
            "prompts": [
                "Explain boundary value analysis cleanly.",
                "Explain equivalence partitioning cleanly.",
                "Explain regression testing cleanly.",
            ],
            "publish_immediately": True,
        },
    ).json()["prompts"]
    prompt_id = prompts[0]["id"]
    prompt_pending_id = prompts[1]["id"]
    prompt_rejected_id = prompts[2]["id"]

    # Onboard with PII & quasi-identifier fields inside survey
    signup = client.post(
        "/api/v1/participants",
        headers={"x-forwarded-for": "203.0.113.55", "user-agent": "SecretTestBrowser/1.0"},
        json={
            "consent": True,
            "participant_code": "SE194007",
            "english_level": "B2",
            "microphone": "USB Mic",
            "birth_year": 2004,
        },
    ).json()
    p_token = signup["participant_token"]
    p_headers = {"x-participant-token": p_token}

    # Inject Google onboarding quasi-identifiers (class_name, referring_lecturer, email, name, student_id)
    with main.db() as c:
        row = c.execute("SELECT survey FROM participants WHERE id=?", (signup["participant_id"],)).fetchone()
        survey_obj = json.loads(row["survey"])
        survey_obj.update({
            "class_name": "SE18A",
            "referring_lecturer": "Lecturer Nguyen",
            "email": "se194007@fpt.edu.vn",
            "name": "Nguyen Van Test",
            "student_id": "SE194007",
        })
        c.execute("UPDATE participants SET survey=? WHERE id=?", (json.dumps(survey_obj), signup["participant_id"]))

    webm_bytes = b"\x1a\x45\xdf\xa3" + b"\x00" * 200
    up = client.post(
        "/api/v1/recordings",
        headers=p_headers,
        data={"prompt_id": prompt_id, "duration": 2.1},
        files={"audio": ("rec.webm", webm_bytes, "audio/webm")},
    )
    assert up.status_code == 200
    rec_id = up.json()["recording_id"]

    # Upload two more recordings and set one to 'pending' and one to 'rejected' (neither may be exported)
    up_pending = client.post(
        "/api/v1/recordings",
        headers=p_headers,
        data={"prompt_id": prompt_pending_id, "duration": 2.0},
        files={"audio": ("pending.webm", webm_bytes, "audio/webm")},
    )
    assert up_pending.status_code == 200
    pending_id = up_pending.json()["recording_id"]

    up_rejected = client.post(
        "/api/v1/recordings",
        headers=p_headers,
        data={"prompt_id": prompt_rejected_id, "duration": 2.0},
        files={"audio": ("rejected.webm", webm_bytes, "audio/webm")},
    )
    assert up_rejected.status_code == 200
    rejected_id = up_rejected.json()["recording_id"]

    with main.db() as c:
        c.execute("UPDATE recordings SET drive_file_id='secret-drive-file-123' WHERE id=?", (rec_id,))
        c.execute("UPDATE recordings SET status='pending' WHERE id=?", (pending_id,))
        c.execute("UPDATE recordings SET status='rejected' WHERE id=?", (rejected_id,))

    manifest = client.get("/api/v1/admin/export/manifest.json", headers=admin_headers).json()
    assert len(manifest) == 1
    assert manifest[0]["recording_id"] == rec_id
    assert manifest[0]["speaker_id"].startswith("SPK_")
    assert len(manifest[0]["speaker_id"]) == 14
    for forbidden_top in ("participant_code", "participant_id", "drive_file_id"):
        assert forbidden_top not in manifest[0]
    assert "SE194007" not in json.dumps(manifest)
    assert "secret-drive-file-123" not in json.dumps(manifest)

    exported_survey = manifest[0]["survey"]
    assert exported_survey["english_level"] == "B2"
    assert exported_survey["microphone"] == "USB Mic"
    for pii_key in (
        "client_ip", "user_agent", "email", "name", "student_id",
        "class_name", "referring_lecturer", "birth_year",
    ):
        assert pii_key not in exported_survey

    csv_res = client.get("/api/v1/admin/export/manifest.csv", headers=admin_headers)
    assert csv_res.status_code == 200
    assert "speaker_id" in csv_res.text
    assert "SE194007" not in csv_res.text
    assert pending_id not in csv_res.text
    assert rejected_id not in csv_res.text

    zip_res = client.get("/api/v1/admin/export/archive.zip", headers=admin_headers)
    assert zip_res.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zip_res.content)) as zf:
        names = zf.namelist()
        assert f"audio/{rec_id}.webm" in names
        assert f"audio/{pending_id}.webm" not in names
        assert f"audio/{rejected_id}.webm" not in names
        z_manifest_raw = zf.read("manifest.json").decode("utf-8")
        z_manifest = json.loads(z_manifest_raw)
        assert len(z_manifest) == 1
        assert z_manifest[0]["speaker_id"] == manifest[0]["speaker_id"]
        assert "participant_code" not in z_manifest[0]
        assert "drive_file_id" not in z_manifest[0]
        assert "SE194007" not in z_manifest_raw
        for pii_key in (
            "client_ip", "user_agent", "email", "name", "student_id",
            "class_name", "referring_lecturer", "birth_year",
        ):
            assert pii_key not in z_manifest[0]["survey"]
        z_csv = zf.read("manifest.csv").decode("utf-8")
        assert "SE194007" not in z_csv
        assert zf.read(f"audio/{rec_id}.webm") == webm_bytes

    # Path confinement check on participant audio stream
    secret_file = tmp_path / "outside_secret.txt"
    secret_file.write_text("TOP_SECRET", encoding="utf-8")
    with main.db() as c:
        c.execute("UPDATE recordings SET storage_key=? WHERE id=?", (str(secret_file), rec_id))

    traversal_res = client.get(f"/api/v1/recordings/{rec_id}/audio", headers=p_headers)
    assert traversal_res.status_code == 404
