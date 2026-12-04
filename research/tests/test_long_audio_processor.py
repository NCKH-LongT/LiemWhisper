"""Tests for long-form VAD audio chunking, overlap term deduplication, WebVTT, and Markdown export."""

import os
import sys
import wave
from types import SimpleNamespace

import numpy as np

src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from liemwhisper.baselines import TaxonomyManager
from liemwhisper.candidate_ranking import ProposedSystemP
from liemwhisper.long_audio_processor import (
    LongFormLectureProcessor,
    export_markdown_index,
    export_webvtt,
    vad_segment_waveform,
)

TAXONOMY_PATH = os.path.abspath(os.path.join(
    os.path.dirname(__file__),
    "..", "..", "..", "..",
    "Data",
    "glossary_taxonomy_v1.json",
))


class _MockLectureASR:
    """Deterministic mock ASR emitting corrupted & canonical ISTQB terms across chunks."""

    def __init__(self):
        self.calls = 0
        self.scripts = [
            "Hôm nay ta học về kiểm thử hộp đen trong phần mềm để áp dụng borrowing value analysis",
            "Boundary Value Analysis giúp phát hiện lỗi tại biên và cần viết tét cây cẩn thận",
            "Tiếp theo hãy kiểm tra code coverage để đánh giá chất lượng",
            "Khi chạy regression testing cần lưu ý các bớt report quan trọng",
            "Cuối cùng ta kiểm tra security testing trước khi phát hành",
        ]

    def transcribe(self, audio, language="vi", beam_size=5, vad_filter=False):
        idx = min(self.calls, len(self.scripts) - 1)
        self.calls += 1
        return [SimpleNamespace(text=self.scripts[idx])], {"duration": len(audio) / 16000.0}


def _make_90s_speech_with_valleys(sample_rate: int = 16000) -> np.ndarray:
    """Constructs a 90s synthetic speech waveform with explicit silence valleys every 15s."""
    n = 90 * sample_rate
    t = np.linspace(0.0, 90.0, n, endpoint=False, dtype=np.float32)
    wave_arr = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    for sec in (15, 30, 45, 60, 75):
        lo = int((sec - 0.5) * sample_rate)
        hi = int((sec + 0.5) * sample_rate)
        wave_arr[lo:hi] = 0.0
    return wave_arr


def test_vad_segment_90s_bounds_and_silence_valleys():
    samples = _make_90s_speech_with_valleys(16000)
    chunks = vad_segment_waveform(
        samples,
        sample_rate=16000,
        min_chunk_sec=8.0,
        max_chunk_sec=25.0,
        overlap_sec=1.0,
        use_silero=False,
    )
    assert len(chunks) >= 4
    assert chunks[0][0] == 0.0
    assert abs(chunks[-1][1] - 90.0) < 0.05

    for i, (s, e, arr) in enumerate(chunks):
        dur = e - s
        if i < len(chunks) - 1:
            assert 8.0 <= dur <= 25.0
            next_s = chunks[i + 1][0]
            assert abs((e - next_s) - 1.0) <= 0.05
        assert len(arr) > 0


def test_long_form_lecture_processor_overlap_dedup_and_exports(tmp_path):
    tax = TaxonomyManager(TAXONOMY_PATH)
    system_p = ProposedSystemP(
        tax,
        acoustic_scorer=None,
        enable_acoustic=False,
        acceptance_threshold=0.50,
    )
    mock_asr = _MockLectureASR()
    processor = LongFormLectureProcessor(
        asr_model=mock_asr,
        system_p=system_p,
        sample_rate=16000,
        min_chunk_sec=8.0,
        max_chunk_sec=25.0,
        overlap_sec=1.0,
    )

    samples = _make_90s_speech_with_valleys(16000)
    res = processor.process_waveform(samples, sample_rate=16000)

    assert len(res["chunks"]) >= 4
    assert abs(res["total_duration_sec"] - 90.0) < 0.05
    # Chunk 0 ends with "Boundary Value Analysis" and chunk 1 starts with "Boundary Value Analysis":
    # overlap boundary deduplication must count it once instead of double-counting at boundary.
    bva_entries = res["term_index"].get("boundary value analysis", [])
    assert len(bva_entries) == 1
    assert "test case" in res["term_index"]
    assert "code coverage" in res["term_index"]

    vtt = export_webvtt(res["chunks"])
    assert vtt.startswith("WEBVTT")
    assert "-->" in vtt
    assert "00:00:00.000 -->" in vtt

    md = export_markdown_index(res)
    assert "# Lecture Terminology Index" in md
    assert "`boundary value analysis`" in md
    assert "Chunk Transcripts" in md

    # File-based path via PCM WAV
    wav_path = tmp_path / "short_lecture.wav"
    pcm = (samples[: 16000 * 10] * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm.tobytes())

    file_res = processor.process_file(str(wav_path))
    assert len(file_res["chunks"]) == 1
    assert abs(file_res["total_duration_sec"] - 10.0) < 0.05


def test_long_form_processor_wires_temp_wav_for_acoustic_and_timestamp_dedup():
    """Verifies chunk waveforms are passed as 16kHz PCM temp WAVs (and unlinked) when acoustic scoring is enabled."""
    tax = TaxonomyManager(TAXONOMY_PATH)

    class _MockAcousticScorer:
        def __init__(self):
            self.seen_paths = []

        def compute_acoustic_delta(self, orig_text, cand_text, audio_path):
            assert audio_path is not None
            assert os.path.exists(audio_path)
            with wave.open(audio_path, "rb") as wf:
                assert wf.getnchannels() == 1
                assert wf.getsampwidth() == 2
                assert wf.getframerate() == 16000
                assert wf.getnframes() > 0
            self.seen_paths.append(audio_path)
            return 0.4

    mock_scorer = _MockAcousticScorer()
    system_p = ProposedSystemP(
        tax,
        acoustic_scorer=mock_scorer,
        enable_acoustic=True,
        acceptance_threshold=0.50,
    )

    class _TwoChunkASR:
        def __init__(self):
            self.calls = 0
            # Chunk 0 has "Unit Testing" very early (approx ~0s, NOT at tail) and "Boundary Value Analysis" at tail.
            # Chunk 1 has "Boundary Value Analysis" at head (overlap dup) and "Unit Testing" later (must NOT dedup).
            self.scripts = [
                "Unit Testing được chạy đầu tiên trong bài này cùng kiểm thử hộp đen để áp dụng borrowing value analysis",
                "Boundary Value Analysis giúp kiểm tra biên và sau đó cuối cùng chạy lại Unit Testing",
            ]

        def transcribe(self, audio, language="vi", beam_size=5, vad_filter=False):
            idx = min(self.calls, len(self.scripts) - 1)
            self.calls += 1
            return [SimpleNamespace(text=self.scripts[idx])], {}

    sr = 16000
    t = np.linspace(0.0, 22.0, 22 * sr, endpoint=False, dtype=np.float32)
    waveform = (0.2 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32)
    # Silence valley around 12s so VAD splits into 2 chunks cleanly
    waveform[int(11.5 * sr): int(12.5 * sr)] = 0.0

    processor = LongFormLectureProcessor(
        asr_model=_TwoChunkASR(),
        system_p=system_p,
        sample_rate=sr,
        min_chunk_sec=8.0,
        max_chunk_sec=15.0,
        overlap_sec=1.0,
    )
    res = processor.process_waveform(waveform, sample_rate=sr)

    assert len(res["chunks"]) == 2
    assert len(mock_scorer.seen_paths) >= 1
    # Every temporary chunk WAV must be unlinked in finally
    assert all(not os.path.exists(p) for p in mock_scorer.seen_paths)

    # Boundary overlap term counted once; distinct non-boundary occurrences counted twice
    assert len(res["term_index"].get("boundary value analysis", [])) == 1
    assert len(res["term_index"].get("unit testing", [])) == 2
    assert "approx_start_sec" in res["term_index"]["unit testing"][0]
