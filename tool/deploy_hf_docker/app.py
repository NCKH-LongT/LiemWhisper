"""LiemWhisper Live STT — Production Hugging Face Docker Space Backend & UI."""
from __future__ import annotations

from collections import deque
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

APP_DIR = Path(__file__).resolve().parent

# Resolve package path seamlessly both inside Docker (/app/liemwhisper) and in repo checkout
_CANDIDATE_SRC_DIRS = [
    APP_DIR,
    APP_DIR.parent.parent / "research" / "src",
]
for d in _CANDIDATE_SRC_DIRS:
    if (d / "liemwhisper" / "candidate_ranking.py").is_file():
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
        break

_CANDIDATE_TAX_PATHS = [
    APP_DIR / "taxonomy" / "glossary_taxonomy_v1.json",
    APP_DIR.parent.parent / "research" / "taxonomy" / "glossary_taxonomy_v1.json",
]
TAXONOMY_PATH = next((str(p) for p in _CANDIDATE_TAX_PATHS if p.is_file()), "")
if not TAXONOMY_PATH:
    raise RuntimeError("Could not locate glossary_taxonomy_v1.json")

from liemwhisper.baselines import TaxonomyManager
from liemwhisper.candidate_ranking import AcousticTeacherForcingScorer, ProposedSystemP

WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "base")
DEVICE = os.getenv("DEVICE", "cpu")
COMPUTE_TYPE = os.getenv("COMPUTE_TYPE", "int8")
MAX_AUDIO_UPLOAD_BYTES = int(os.getenv("MAX_AUDIO_UPLOAD_BYTES", str(15 * 1024 * 1024)))
HF_RATE_LIMIT_PER_MIN = int(os.getenv("HF_RATE_LIMIT_PER_MIN", "30"))

taxonomy = TaxonomyManager(TAXONOMY_PATH)

_model_lock = threading.Lock()
_shared_whisper: Any = None
_acoustic_scorer: Optional[AcousticTeacherForcingScorer] = None

# Maintain two lightweight ranker instances sharing the same taxonomy (Zero-Alias vs Curated Alias)
_systems: dict[tuple[bool, bool], ProposedSystemP] = {}

_rate_limit_lock = threading.Lock()
_rate_limit_buckets: dict[str, deque[float]] = {}


def reset_rate_limiter() -> None:
    """Clear per-IP sliding-window request timestamps."""
    with _rate_limit_lock:
        _rate_limit_buckets.clear()


def _get_client_ip(request: Optional[Request]) -> str:
    if request is None:
        return "unknown"
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip() or "unknown"
    return request.client.host if request.client else "unknown"


def _enforce_rate_limit(request: Optional[Request]) -> None:
    """Enforce a 60-second sliding-window per-IP rate limit (HTTP 429 on burst)."""
    limit = int(HF_RATE_LIMIT_PER_MIN)
    if limit <= 0:
        return
    ip = _get_client_ip(request)
    now = time.monotonic()
    cutoff = now - 60.0
    with _rate_limit_lock:
        bucket = _rate_limit_buckets.setdefault(ip, deque())
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= limit:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded ({limit} requests/min per IP). Please retry shortly.",
            )
        bucket.append(now)


def get_whisper_model():
    global _shared_whisper
    if _shared_whisper is not None:
        return _shared_whisper
    with _model_lock:
        if _shared_whisper is None:
            from faster_whisper import WhisperModel
            _shared_whisper = WhisperModel(
                WHISPER_MODEL_SIZE,
                device=DEVICE,
                compute_type=COMPUTE_TYPE,
            )
    return _shared_whisper


def get_system_p(zero_alias: bool = False, use_acoustic: bool = False) -> ProposedSystemP:
    global _acoustic_scorer
    scorer = None
    if use_acoustic:
        if _acoustic_scorer is None:
            model = get_whisper_model()
            _acoustic_scorer = AcousticTeacherForcingScorer(
                model_size=WHISPER_MODEL_SIZE,
                device=DEVICE,
                compute_type=COMPUTE_TYPE,
                whisper_model=model,
            )
            _acoustic_scorer.load_model()
        scorer = _acoustic_scorer

    key = (bool(zero_alias), bool(use_acoustic and scorer is not None))
    if key not in _systems:
        _systems[key] = ProposedSystemP(
            taxonomy=taxonomy,
            acoustic_scorer=scorer,
            generator_threshold=0.45,
            acceptance_threshold=0.50,
            enable_acoustic=key[1],
            enable_context=True,
            enable_phonetic=True,
            enable_gate=True,
            enable_aliases=(not zero_alias),
        )
    return _systems[key]


def normalize_to_wav16k(src_path: str, dst_path: str) -> None:
    """Convert WebM/MP4/MP3/M4A/WAV audio to 16 kHz mono 16-bit PCM WAV using PyAV or ffmpeg."""
    try:
        import av

        container = av.open(src_path)
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        out_container = av.open(dst_path, "w")
        out_stream = out_container.add_stream("pcm_s16le", rate=16000)
        out_stream.layout = "mono"
        try:
            for frame in container.decode(audio=0):
                for rf in resampler.resample(frame):
                    for pkt in out_stream.encode(rf):
                        out_container.mux(pkt)
            for pkt in out_stream.encode(None):
                out_container.mux(pkt)
        finally:
            out_container.close()
            container.close()
        return
    except Exception:
        pass

    subprocess.run(
        ["ffmpeg", "-y", "-i", src_path, "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", dst_path],
        check=True,
        capture_output=True,
    )


app = FastAPI(title="LiemWhisper Live STT Space", version="1.0.0")


class TextProcessRequest(BaseModel):
    text: str
    zero_alias: bool = False


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_size": WHISPER_MODEL_SIZE,
        "device": DEVICE,
        "compute_type": COMPUTE_TYPE,
        "whisper_loaded": _shared_whisper is not None,
        "taxonomy_categories": len(taxonomy.categories),
        "taxonomy_terms": len(taxonomy.canonical_terms),
        "max_audio_upload_bytes": int(MAX_AUDIO_UPLOAD_BYTES),
        "rate_limit_per_min": int(HF_RATE_LIMIT_PER_MIN),
    }


@app.post("/api/process_text")
def process_text(req: TextProcessRequest, request: Request):
    _enforce_rate_limit(request)
    t0 = time.perf_counter()
    sys_p = get_system_p(zero_alias=req.zero_alias, use_acoustic=False)
    res = sys_p.process_utterance(req.text, audio_path=None, return_timing=True)
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "mode": "zero_alias_g2p" if req.zero_alias else "curated_alias_and_g2p",
        "raw_asr": req.text,
        "revised_transcript": res["revised_transcript"],
        "accepted_changes": res["accepted_changes"],
        "predicted_terms": [{"term": t.term, "category": t.category} for t in res["predicted_terms"]],
        "timing_ms": res.get("timing", {}),
        "total_latency_ms": dt_ms,
    }


@app.post("/api/transcribe")
async def transcribe_audio(
    request: Request,
    file: UploadFile = File(...),
    zero_alias: bool = Form(False),
    use_acoustic: bool = Form(True),
):
    _enforce_rate_limit(request)
    max_bytes = int(MAX_AUDIO_UPLOAD_BYTES)
    payload = await file.read(max_bytes + 1)
    if len(payload) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded audio exceeds {max_bytes} byte limit.",
        )
    if len(payload) < 64:
        raise HTTPException(422, "Uploaded audio is empty or too short.")

    ext = os.path.splitext(file.filename or "")[1] or ".webm"
    raw_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext).name
    wav_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav").name

    try:
        with open(raw_tmp, "wb") as f:
            f.write(payload)

        try:
            normalize_to_wav16k(raw_tmp, wav_tmp)
            active_audio = wav_tmp
        except Exception:
            active_audio = raw_tmp

        t_asr0 = time.perf_counter()
        model = get_whisper_model()
        segments, _ = model.transcribe(active_audio, language="vi", beam_size=5, vad_filter=False)
        raw_asr = " ".join(seg.text for seg in segments).strip()
        asr_ms = round((time.perf_counter() - t_asr0) * 1000.0, 2)

        t_post0 = time.perf_counter()
        sys_p = get_system_p(zero_alias=zero_alias, use_acoustic=use_acoustic)
        res = sys_p.process_utterance(raw_asr, audio_path=active_audio, return_timing=True)
        post_ms = round((time.perf_counter() - t_post0) * 1000.0, 2)

        return {
            "mode": "zero_alias_g2p" if zero_alias else "curated_alias_and_g2p",
            "acoustic_enabled": use_acoustic,
            "raw_asr": raw_asr,
            "revised_transcript": res["revised_transcript"],
            "accepted_changes": res["accepted_changes"],
            "predicted_terms": [{"term": t.term, "category": t.category} for t in res["predicted_terms"]],
            "asr_latency_ms": asr_ms,
            "post_latency_ms": post_ms,
            "total_latency_ms": round(asr_ms + post_ms, 2),
            "timing_ms": res.get("timing", {}),
        }
    finally:
        for p in (raw_tmp, wav_tmp):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass


@app.get("/", response_class=HTMLResponse)
def studio_ui():
    return """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>LiemWhisper Live STT (Real Faster-Whisper + G2P Gate)</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; max-width: 960px; margin: 24px auto; padding: 0 16px; color: #1e293b; background: #f8fafc; }
    .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 18px; margin-bottom: 18px; }
    h1 { margin: 0 0 6px; font-size: 22px; }
    .sub { color: #475569; font-size: 14px; margin-bottom: 14px; }
    button { cursor: pointer; border-radius: 8px; border: 1px solid #cbd5e1; padding: 8px 14px; font-weight: 600; background: #fff; }
    button.primary { background: #2563eb; color: #fff; border-color: #2563eb; }
    button.danger { background: #dc2626; color: #fff; border-color: #dc2626; }
    textarea { width: 100%; box-sizing: border-box; padding: 10px; border-radius: 8px; border: 1px solid #cbd5e1; font-size: 14px; }
    .row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-top: 10px; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 12px; }
    @media (max-width: 700px) { .grid { grid-template-columns: 1fr; } }
    .box { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; min-height: 70px; }
    .badge { display: inline-block; padding: 3px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #dbeafe; color: #1e40af; margin: 2px; }
  </style>
</head>
<body>
  <h1>LiemWhisper Live STT (Real PyTorch / Faster-Whisper Engine)</h1>
  <div class="sub">Chạy mô hình Whisper + Cross-Lingual G2P + Safety Gating thật trên server (hỗ trợ cả Safari iOS / Mobile qua MediaRecorder).</div>

  <div class="card">
    <h3>1. Ghi âm trực tiếp hoặc tải file âm thanh (.wav, .m4a, .webm, .mp3)</h3>
    <div class="row">
      <button id="recBtn" class="primary" onclick="toggleMic()">Bắt đầu ghi âm Micro</button>
      <input type="file" id="audioFile" accept="audio/*" />
      <button onclick="uploadSelectedAudio()">Nhận dạng File đã chọn</button>
    </div>
    <div class="row">
      <label><input type="checkbox" id="optZeroAlias" /> Bật chế độ <b>Zero-Alias Algorithmic G2P</b> (không dùng bảng alias)</label>
      <label><input type="checkbox" id="optAcoustic" checked /> Bật <b>Teacher-Forced Acoustic Verification</b></label>
    </div>
    <p id="audioStatus" style="font-size:13px;color:#475569;"></p>
    <audio id="player" controls style="width:100%;display:none;"></audio>
  </div>

  <div class="card">
    <h3>2. Thử nghiệm nhanh trên Text bị sai phiên âm</h3>
    <textarea id="txtInput" rows="3" placeholder="Nhập câu Whisper chép sai..."></textarea>
    <div class="row">
      <button class="primary" onclick="runText()">Chạy LiemWhisper Ranking</button>
      <button onclick="document.getElementById('txtInput').value='Chỉ số code code gray đo lường tỷ lệ câu lệnh, trong khi bao đa ri giúp kiểm thử giá trị biên.'">Mẫu ISTQB</button>
      <button onclick="document.getElementById('txtInput').value='Trong quá trình kiểm thử hệ thống, QA cần kiểm tra Jason Skima Validation và data lig A.'">Mẫu Cross-Domain</button>
    </div>
  </div>

  <div class="card" id="resultCard" style="display:none;">
    <h3>Kết quả phân tích (<span id="latencyInfo"></span>)</h3>
    <div class="grid">
      <div class="box"><b>Raw ASR Input:</b><div id="outRaw" style="margin-top:6px;color:#b91c1c;"></div></div>
      <div class="box"><b>LiemWhisper Revised:</b><div id="outRev" style="margin-top:6px;color:#15803d;font-weight:600;"></div></div>
    </div>
    <div class="box" style="margin-top:12px;">
      <b>Thay đổi được phép &amp; Danh mục:</b>
      <div id="outChanges" style="margin-top:6px;"></div>
    </div>
  </div>

<script>
let mediaRecorder = null;
let audioChunks = [];
let recording = false;

async function toggleMic() {
  const btn = document.getElementById('recBtn');
  const st = document.getElementById('audioStatus');
  if (recording && mediaRecorder) {
    mediaRecorder.stop();
    recording = false;
    btn.textContent = 'Bắt đầu ghi âm Micro';
    btn.className = 'primary';
    st.textContent = 'Đang gửi audio lên server Whisper...';
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioChunks = [];
    mediaRecorder = new MediaRecorder(stream);
    mediaRecorder.ondataavailable = (e) => { if (e.data && e.data.size > 0) audioChunks.push(e.data); };
    mediaRecorder.onstop = async () => {
      stream.getTracks().forEach(t => t.stop());
      const blob = new Blob(audioChunks, { type: mediaRecorder.mimeType || 'audio/webm' });
      const player = document.getElementById('player');
      player.src = URL.createObjectURL(blob);
      player.style.display = 'block';
      await sendAudioBlob(blob, 'mic_recording.webm');
    };
    mediaRecorder.start();
    recording = true;
    btn.textContent = 'Dừng & Chạy LiemWhisper';
    btn.className = 'danger';
    st.textContent = 'Đang thu âm trực tiếp qua MediaRecorder...';
  } catch (err) {
    st.textContent = 'Không mở được micro: ' + err.message;
  }
}

async function uploadSelectedAudio() {
  const input = document.getElementById('audioFile');
  if (!input.files || !input.files[0]) { alert('Chọn file âm thanh trước.'); return; }
  await sendAudioBlob(input.files[0], input.files[0].name);
}

async function sendAudioBlob(blob, filename) {
  const st = document.getElementById('audioStatus');
  const fd = new FormData();
  fd.append('file', blob, filename);
  fd.append('zero_alias', document.getElementById('optZeroAlias').checked);
  fd.append('use_acoustic', document.getElementById('optAcoustic').checked);
  try {
    const res = await fetch('/api/transcribe', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Server error');
    showResult(data);
    st.textContent = 'Hoàn tất (' + data.total_latency_ms + ' ms)';
  } catch (err) {
    st.textContent = 'Lỗi: ' + err.message;
  }
}

async function runText() {
  const text = document.getElementById('txtInput').value.trim();
  if (!text) return;
  const res = await fetch('/api/process_text', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      text,
      zero_alias: document.getElementById('optZeroAlias').checked
    })
  });
  const data = await res.json();
  showResult(data);
}

function showResult(data) {
  document.getElementById('resultCard').style.display = 'block';
  document.getElementById('latencyInfo').textContent = (data.total_latency_ms || 0) + ' ms · ' + (data.mode || '');
  document.getElementById('outRaw').textContent = data.raw_asr || '';
  document.getElementById('outRev').textContent = data.revised_transcript || '';
  const chg = data.accepted_changes || [];
  document.getElementById('outChanges').innerHTML = chg.length
    ? chg.map(c => '<span class="badge">' + c.original_span + ' → ' + c.replacement + ' [' + c.category + ']</span>').join(' ')
    : '<i>Không có thay đổi (Safe Retention)</i>';
}
</script>
</body>
</html>
"""
