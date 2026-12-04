"""
Long-Form Lecture VAD Chunker & Timestamped Terminology Indexer
=================================================================
Processes arbitrary-length technical lectures (WAV or float32 waveform arrays):
1. Splits long audio into overlapping speech-coherent chunks ([min_chunk_sec, max_chunk_sec])
   using optional Silero VAD or a deterministic RMS silence-valley detector.
2. Runs duck-typed ASR transcription + ``ProposedSystemP`` term correction per chunk.
3. Deduplicates terminology occurrences falling inside consecutive chunk overlap boundaries.
4. Exports timestamped WebVTT subtitles (``export_webvtt``) and Markdown terminology
   indexes (``export_markdown_index``).
"""

import os
import tempfile
import wave
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from .evaluation import TerminologyOccurrence, TextNormalizer
except (ImportError, ValueError):
    from evaluation import TerminologyOccurrence, TextNormalizer


@dataclass
class SegmentChunk:
    chunk_id: int
    start_sec: float
    end_sec: float
    text: str
    revised_text: str
    terms: List[Dict[str, Any]] = field(default_factory=list)


def _to_mono_float32(samples: Sequence[float]) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1).astype(np.float32)
    return arr.reshape(-1)


def _resample_to_16k(samples: np.ndarray, orig_sr: int) -> np.ndarray:
    """Linearly resamples a 1D float32 mono waveform to 16 kHz when orig_sr != 16000."""
    if orig_sr == 16000 or len(samples) == 0:
        return samples
    target_len = max(1, int(round(len(samples) * (16000.0 / float(orig_sr)))))
    x_old = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


def _write_temp_pcm_wav(samples: np.ndarray, orig_sr: int) -> str:
    """Writes a chunk waveform as a 16 kHz mono 16-bit PCM WAV file and returns its path."""
    wav_16k = _resample_to_16k(samples, orig_sr)
    pcm = (np.clip(wav_16k, -1.0, 1.0) * 32767.0).astype(np.int16)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_path = tmp.name
    tmp.close()
    try:
        with wave.open(tmp_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm.tobytes())
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
    return tmp_path


def _try_silero_boundaries(samples: np.ndarray, sample_rate: int) -> Optional[List[Tuple[int, int]]]:
    """Attempts optional Silero VAD speech timestamp detection; returns None if unavailable."""
    try:
        from silero_vad import get_speech_timestamps, load_silero_vad  # type: ignore
        import torch

        model = load_silero_vad()
        tensor = torch.from_numpy(samples)
        stamps = get_speech_timestamps(tensor, model, sampling_rate=sample_rate)
        if not stamps:
            return None
        return [(int(s["start"]), int(s["end"])) for s in stamps]
    except Exception:
        return None


def vad_segment_waveform(
    samples: Sequence[float],
    sample_rate: int = 16000,
    min_chunk_sec: float = 8.0,
    max_chunk_sec: float = 25.0,
    overlap_sec: float = 1.0,
    use_silero: bool = False,
) -> List[Tuple[float, float, np.ndarray]]:
    """Segments a 1D waveform into overlapping chunks bounded by ``[min_chunk_sec, max_chunk_sec]``.

    Uses Silero VAD speech timestamps when ``use_silero=True`` and installed, otherwise
    falls back to a deterministic minimum-RMS silence-valley boundary finder.
    """
    arr = _to_mono_float32(samples)
    n_samples = len(arr)
    if n_samples == 0:
        return []

    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if min_chunk_sec <= 0 or max_chunk_sec < min_chunk_sec:
        raise ValueError("Require 0 < min_chunk_sec <= max_chunk_sec")
    if overlap_sec < 0 or overlap_sec >= min_chunk_sec:
        raise ValueError("Require 0 <= overlap_sec < min_chunk_sec")

    min_samples = int(round(min_chunk_sec * sample_rate))
    max_samples = int(round(max_chunk_sec * sample_rate))
    overlap_samples = int(round(overlap_sec * sample_rate))

    if n_samples <= max_samples:
        return [(0.0, round(n_samples / sample_rate, 3), arr)]

    silero_gaps: List[int] = []
    if use_silero:
        speech_spans = _try_silero_boundaries(arr, sample_rate)
        if speech_spans:
            for k in range(len(speech_spans) - 1):
                gap_mid = (speech_spans[k][1] + speech_spans[k + 1][0]) // 2
                silero_gaps.append(gap_mid)

    frame_samples = max(1, int(round(0.05 * sample_rate)))  # 50 ms RMS frames
    chunks: List[Tuple[float, float, np.ndarray]] = []
    pos = 0

    while pos < n_samples:
        if n_samples - pos <= max_samples:
            end_pos = n_samples
            chunks.append((round(pos / sample_rate, 3), round(end_pos / sample_rate, 3), arr[pos:end_pos]))
            break

        search_lo = min(n_samples, pos + min_samples)
        search_hi = min(n_samples, pos + max_samples)

        split_pos = None
        if silero_gaps:
            valid_gaps = [g for g in silero_gaps if search_lo <= g <= search_hi]
            if valid_gaps:
                target = pos + int(0.75 * max_samples)
                split_pos = min(valid_gaps, key=lambda g: abs(g - target))

        if split_pos is None:
            region = arr[search_lo:search_hi]
            n_frames = len(region) // frame_samples
            if n_frames > 0:
                trimmed = region[: n_frames * frame_samples].reshape(n_frames, frame_samples)
                rms = np.sqrt(np.mean(trimmed * trimmed, axis=1))
                # Deterministic tie-breaker: prefer silence valley closest to 75% of search window
                min_rms = float(np.min(rms))
                valley_idxs = np.where(rms <= min_rms + 1e-6)[0]
                target_idx = int(0.75 * n_frames)
                best_idx = int(valley_idxs[np.argmin(np.abs(valley_idxs - target_idx))])
                split_pos = search_lo + best_idx * frame_samples + frame_samples // 2
            else:
                split_pos = search_hi

        split_pos = max(search_lo, min(search_hi, split_pos))
        chunks.append((round(pos / sample_rate, 3), round(split_pos / sample_rate, 3), arr[pos:split_pos]))

        next_pos = split_pos - overlap_samples
        if next_pos <= pos:
            next_pos = pos + max(1, min_samples // 2)
        pos = next_pos

    return chunks


def _extract_transcript_from_asr(asr_result: Any) -> str:
    if asr_result is None:
        return ""
    if isinstance(asr_result, str):
        return asr_result.strip()
    if isinstance(asr_result, dict):
        return str(asr_result.get("text", "")).strip()
    if isinstance(asr_result, tuple) and len(asr_result) >= 1:
        segments = asr_result[0]
        if isinstance(segments, str):
            return segments.strip()
        parts: List[str] = []
        for seg in segments:
            if hasattr(seg, "text"):
                parts.append(str(seg.text))
            elif isinstance(seg, dict):
                parts.append(str(seg.get("text", "")))
            else:
                parts.append(str(seg))
        return " ".join(p.strip() for p in parts if p.strip()).strip()
    if hasattr(asr_result, "__iter__"):
        parts = []
        for seg in asr_result:
            parts.append(str(getattr(seg, "text", seg)))
        return " ".join(p.strip() for p in parts if p.strip()).strip()
    return str(asr_result).strip()


def _format_vtt_time(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000.0)))
    ms = total_ms % 1000
    total_sec = total_ms // 1000
    sec = total_sec % 60
    total_min = total_sec // 60
    minutes = total_min % 60
    hours = total_min // 60
    return f"{hours:02d}:{minutes:02d}:{sec:02d}.{ms:03d}"


def export_webvtt(chunks: Sequence[SegmentChunk]) -> str:
    """Renders processed chunks into valid WebVTT subtitle text."""
    lines = ["WEBVTT", ""]
    for idx, ch in enumerate(chunks, start=1):
        lines.append(str(idx))
        lines.append(f"{_format_vtt_time(ch.start_sec)} --> {_format_vtt_time(ch.end_sec)}")
        lines.append((ch.revised_text or ch.text or "").strip())
        lines.append("")
    return "\n".join(lines)


def export_markdown_index(result: Dict[str, Any]) -> str:
    """Renders a timestamped Markdown terminology index and full transcript summary."""
    chunks: List[SegmentChunk] = result.get("chunks", [])
    term_index: Dict[str, List[Dict[str, Any]]] = result.get("term_index", {})

    lines = [
        "# Lecture Terminology Index",
        "",
        f"- **Chunks processed**: {len(chunks)}",
        f"- **Unique canonical terms detected**: {len(term_index)}",
        "",
        "## Timestamped Terms",
        "",
        "| Term | Category | Timestamps |",
        "| :--- | :--- | :--- |",
    ]
    for term_key in sorted(term_index.keys()):
        entries = term_index[term_key]
        cat = entries[0].get("category", "Unassigned") if entries else "Unassigned"
        stamps = ", ".join(
            f"[{_format_vtt_time(e['start_sec'])} - {_format_vtt_time(e['end_sec'])}]"
            for e in entries
        )
        lines.append(f"| `{term_key}` | {cat} | {stamps} |")

    lines.extend(["", "## Chunk Transcripts", ""])
    for ch in chunks:
        lines.append(
            f"- **[{_format_vtt_time(ch.start_sec)} - {_format_vtt_time(ch.end_sec)}]** "
            f"{ch.revised_text or ch.text}"
        )
    lines.append("")
    return "\n".join(lines)


class LongFormLectureProcessor:
    """End-to-end chunked VAD + ASR + LiemWhisper processor for long lecture recordings."""

    def __init__(
        self,
        asr_model: Any,
        system_p: Any,
        sample_rate: int = 16000,
        min_chunk_sec: float = 8.0,
        max_chunk_sec: float = 25.0,
        overlap_sec: float = 1.0,
        use_silero: bool = False,
    ):
        self.asr_model = asr_model
        self.system_p = system_p
        self.sample_rate = sample_rate
        self.min_chunk_sec = min_chunk_sec
        self.max_chunk_sec = max_chunk_sec
        self.overlap_sec = overlap_sec
        self.use_silero = use_silero

    def _transcribe_chunk(self, chunk_samples: np.ndarray, start_sec: float, end_sec: float) -> str:
        if self.asr_model is None:
            return ""
        try:
            res = self.asr_model.transcribe(
                chunk_samples,
                language="vi",
                beam_size=5,
                vad_filter=False,
            )
        except TypeError:
            res = self.asr_model.transcribe(chunk_samples)
        return _extract_transcript_from_asr(res)

    @staticmethod
    def _locate_term_token_indices(revised_words: List[str], term_words: List[str]) -> List[int]:
        if not revised_words or not term_words:
            return []
        m = len(term_words)
        starts = []
        for i in range(len(revised_words) - m + 1):
            if revised_words[i:i + m] == term_words:
                starts.append(i)
        return starts

    def process_waveform(
        self,
        samples: Sequence[float],
        sample_rate: Optional[int] = None,
    ) -> Dict[str, Any]:
        sr = sample_rate or self.sample_rate
        segmented = vad_segment_waveform(
            samples=samples,
            sample_rate=sr,
            min_chunk_sec=self.min_chunk_sec,
            max_chunk_sec=self.max_chunk_sec,
            overlap_sec=self.overlap_sec,
            use_silero=self.use_silero,
        )

        use_acoustic = (
            getattr(self.system_p, "acoustic_scorer", None) is not None
            and bool(getattr(getattr(self.system_p, "ranker", None), "enable_acoustic", False))
        )

        chunks: List[SegmentChunk] = []
        term_index: Dict[str, List[Dict[str, Any]]] = {}
        prev_tail_terms: Dict[str, List[Tuple[float, float]]] = {}
        prev_start_sec: float = 0.0
        prev_end_sec: float = -1.0

        for chunk_id, (start_sec, end_sec, chunk_arr) in enumerate(segmented):
            raw_text = self._transcribe_chunk(chunk_arr, start_sec, end_sec)
            if use_acoustic:
                tmp_wav = _write_temp_pcm_wav(chunk_arr, sr)
                try:
                    p_res = self.system_p.process_utterance(raw_text, audio_path=tmp_wav)
                finally:
                    ac_cache = getattr(self.system_p.acoustic_scorer, "_audio_cache", None)
                    if isinstance(ac_cache, dict):
                        ac_cache.pop(tmp_wav, None)
                    if os.path.exists(tmp_wav):
                        os.unlink(tmp_wav)
            else:
                p_res = self.system_p.process_utterance(raw_text, audio_path=None)

            revised = p_res.get("revised_transcript", raw_text)
            pred_terms: List[TerminologyOccurrence] = p_res.get("predicted_terms", [])

            revised_words = TextNormalizer.word_tokenize(revised)
            n_words = max(1, len(revised_words))
            chunk_dur = max(0.0, end_sec - start_sec)
            prev_dur = max(0.0, prev_end_sec - prev_start_sec)
            overlap_dur = (
                max(0.0, prev_end_sec - start_sec)
                if (prev_end_sec > start_sec and self.overlap_sec > 0.0)
                else 0.0
            )
            boundary_tol_sec = max(self.overlap_sec * 2.5, 2.5)

            dedup_terms: List[Dict[str, Any]] = []
            curr_tail_terms: Dict[str, List[Tuple[float, float]]] = {}
            seen_occurrence_cursor: Dict[str, int] = {}

            for occ in pred_terms:
                term_key = occ.term
                term_tokens = TextNormalizer.word_tokenize(term_key)
                positions = self._locate_term_token_indices(revised_words, term_tokens)
                cursor_idx = seen_occurrence_cursor.get(term_key, 0)
                if cursor_idx < len(positions):
                    word_pos = positions[cursor_idx]
                    seen_occurrence_cursor[term_key] = cursor_idx + 1
                else:
                    word_pos = 0

                rel_pos = word_pos / n_words
                approx_start_sec = round(start_sec + (word_pos / n_words) * chunk_dur, 3)
                approx_end_sec = round(
                    start_sec + (min(n_words, word_pos + max(1, len(term_tokens))) / n_words) * chunk_dur,
                    3,
                )

                in_head_tokens = (rel_pos <= 0.35) or (word_pos <= 4)
                in_head_time = (
                    approx_start_sec <= prev_end_sec + boundary_tol_sec
                    and approx_start_sec <= start_sec + max(boundary_tol_sec, 0.35 * chunk_dur)
                )
                in_head_boundary = in_head_tokens and in_head_time

                in_tail_tokens = (rel_pos >= 0.65) or (word_pos + len(term_tokens) >= n_words - 4)
                in_tail_time = approx_end_sec >= end_sec - max(boundary_tol_sec, 0.35 * chunk_dur)
                in_tail_boundary = in_tail_tokens or in_tail_time

                is_overlap_dup = False
                if overlap_dur > 0.0 and term_key in prev_tail_terms and in_head_boundary:
                    max_gap_sec = max(boundary_tol_sec, overlap_dur + 2.5, 0.25 * max(chunk_dur, prev_dur))
                    for p_idx, (prev_s, prev_e) in enumerate(prev_tail_terms[term_key]):
                        if (
                            abs(approx_start_sec - prev_s) <= max_gap_sec
                            or abs(approx_start_sec - prev_e) <= max_gap_sec
                        ):
                            is_overlap_dup = True
                            prev_tail_terms[term_key].pop(p_idx)
                            break

                if in_tail_boundary:
                    curr_tail_terms.setdefault(term_key, []).append((approx_start_sec, approx_end_sec))

                if is_overlap_dup:
                    continue

                entry = {
                    "chunk_id": chunk_id,
                    "term": term_key,
                    "category": occ.category,
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "approx_start_sec": approx_start_sec,
                    "approx_end_sec": approx_end_sec,
                    "word_pos": word_pos,
                }
                dedup_terms.append(entry)
                term_index.setdefault(term_key, []).append(entry)

            chunks.append(
                SegmentChunk(
                    chunk_id=chunk_id,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    text=raw_text,
                    revised_text=revised,
                    terms=dedup_terms,
                )
            )
            prev_tail_terms = curr_tail_terms
            prev_start_sec = start_sec
            prev_end_sec = end_sec

        full_transcript = " ".join(c.revised_text for c in chunks if c.revised_text).strip()
        result = {
            "sample_rate": sr,
            "total_duration_sec": round(len(_to_mono_float32(samples)) / sr, 3),
            "chunks": chunks,
            "full_revised_transcript": full_transcript,
            "term_index": term_index,
        }
        return result

    def process_file(self, audio_path: str) -> Dict[str, Any]:
        """Loads a WAV/audio file cleanly and runs chunked processing."""
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        try:
            with wave.open(audio_path, "rb") as wf:
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                sr = wf.getframerate()
                raw_bytes = wf.readframes(wf.getnframes())
            if sampwidth == 2:
                arr = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            elif sampwidth == 4:
                arr = np.frombuffer(raw_bytes, dtype=np.int32).astype(np.float32) / 2147483648.0
            else:
                arr = (np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            if n_channels > 1:
                arr = arr.reshape(-1, n_channels).mean(axis=1).astype(np.float32)
            return self.process_waveform(arr, sample_rate=sr)
        except wave.Error:
            import faster_whisper.audio

            arr = faster_whisper.audio.decode_audio(audio_path, sampling_rate=self.sample_rate)
            return self.process_waveform(arr, sample_rate=self.sample_rate)
