#!/usr/bin/env python3
"""
Q3 Master Benchmark: Backfill, Val Calibration, 9-System Evaluation,
Clustered Two-Sided Bootstrap + Holm-Bonferroni, N=245 Latency/RTF,
Qualitative Error Analysis, No-Term Control, and Long-Form Lecture Test
========================================================================
Artifacts produced under Data/benchmark_results/:
  - acoustic_cache_whisper_tiny.json (Whisper-Tiny 39M CTranslate2 int8, NOT legacy cache)
  - q3_master_benchmark.json
  - q3_master_benchmark.md
  - latency_rtf_full_245.csv
  - qualitative_error_analysis.json
  - noterm_hallucination_eval.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
import time
import wave
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F

ROOT = Path(r"d:\University\Capstone")
if not (ROOT / "Data").exists():
    ROOT = Path(__file__).resolve().parents[4]

RESEARCH_DIR = ROOT / "Liem" / "LiemWhisper" / "research"
SRC_DIR = RESEARCH_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from liemwhisper.baselines import ExactMatchingBaseline, LexicalFuzzyMatcher, TaxonomyManager
from liemwhisper.candidate_ranking import (
    AcousticTeacherForcingScorer,
    EvidenceRanker,
    HybridB1SelectiveGate,
    ProposedSystemP,
    solve_mwis_spans,
)
from liemwhisper.evaluation import (
    ASRMetricsCalculator,
    SafetyMetricsEvaluator,
    TerminologyEvaluator,
    TerminologyOccurrence,
    TextNormalizer,
)
from liemwhisper.long_audio_processor import LongFormLectureProcessor, export_markdown_index, export_webvtt
from liemwhisper.neural_corrector import NeuralErrorCorrector
from liemwhisper.open_vocab_contrastive import AudioTextContrastiveModel, CrossAttentionContrastiveModel

DATA_DIR = ROOT / "Data"
BENCH_DIR = DATA_DIR / "benchmark_results"
WAV_DIR = DATA_DIR / "wav_16k"
MANIFEST_PATH = DATA_DIR / "gold_with_asr_v2_clean.csv"
TAXONOMY_PATH = DATA_DIR / "glossary_taxonomy_v1.json"
B1_CACHE_PATH = BENCH_DIR / "asr_b1_glossary_prompting.csv"
PHO_CACHE_PATH = BENCH_DIR / "asr_phowhisper_small_test.csv"
NOTERM_PATH = DATA_DIR / "benchmark_100_noterm_vn.csv"
WHISPER_TINY_CT2_DIR = DATA_DIR / "models" / "whisper_tiny_ct2"
TINY_CACHE_PATH = BENCH_DIR / "acoustic_cache_whisper_tiny.json"
T5_LORA_DIR = DATA_DIR / "models" / "neural_corrector_t5_lora"
FEAT_DIR = DATA_DIR / "features_contrastive_q3"
Q3_CONTRASTIVE_JSON = BENCH_DIR / "q3_contrastive_unseen.json"


def cleanup_temp_debug_files(bench_dir: Path) -> List[str]:
    """Remove stale temporary debug/timing files while keeping real caches intact."""
    removed: List[str] = []
    for pat in ("_dbg*.json", "_timing*.json", "_live_smoke*.json"):
        for p in bench_dir.glob(pat):
            try:
                p.unlink()
                removed.append(p.name)
            except OSError:
                pass
    return removed


def canon_audio_path(wav_file: str) -> str:
    """Return canonical path string so cache keys remain 100% consistent."""
    return str((WAV_DIR / str(wav_file)).resolve())


class AuditedWhisperTinyScorer(AcousticTeacherForcingScorer):
    """Acoustic scorer tracking both token-query hits and (orig, cand) pair coverage."""

    def __init__(
        self,
        model_size: str = str(WHISPER_TINY_CT2_DIR),
        device: str = "cpu",
        compute_type: str = "int8",
        cache_file: Optional[str] = str(TINY_CACHE_PATH),
    ):
        super().__init__(
            model_size=model_size,
            device=device,
            compute_type=compute_type,
            cache_file=cache_file,
        )
        self.pair_queries = 0
        self.pair_cache_hits = 0

    def reset_cache_stats(self) -> None:
        super().reset_cache_stats()
        self.pair_queries = 0
        self.pair_cache_hits = 0

    def _canonical_path(self, audio_path: str) -> str:
        return str(Path(audio_path).resolve()) if audio_path else ""

    def compute_sentence_logprobs_batch(self, texts: List[str], audio_path: str) -> List[float]:
        norm_path = self._canonical_path(audio_path)
        if texts:
            orig_key = (norm_path, texts[0])
            orig_cached = orig_key in self._logprob_cache and self._logprob_cache[orig_key] > -90.0
            for cand_txt in texts[1:]:
                self.pair_queries += 1
                cand_key = (norm_path, cand_txt)
                if orig_cached and cand_key in self._logprob_cache and self._logprob_cache[cand_key] > -90.0:
                    self.pair_cache_hits += 1
        return super().compute_sentence_logprobs_batch(texts, norm_path)

    def get_cache_stats(self) -> Dict[str, Any]:
        stats = super().get_cache_stats()
        stats["pair_queries"] = self.pair_queries
        stats["pair_cache_hits"] = self.pair_cache_hits
        stats["pair_hit_rate_pct"] = round(
            (self.pair_cache_hits / self.pair_queries * 100.0) if self.pair_queries > 0 else 100.0,
            2,
        )
        stats["query_hit_rate_pct"] = round(stats["hit_rate"] * 100.0, 2)
        return stats


class CachedContrastiveTermScorer:
    """Unified Stage 2 -> Stage 3 scorer backed by Benchmark A models and cached features."""

    def __init__(self, tax: TaxonomyManager, arch_preference: str = "auto"):
        self.tax = tax
        self.terms_253 = list(tax.canonical_terms)
        self.term_to_253 = {t: i for i, t in enumerate(self.terms_253)}
        self.term_norm_to_253 = {TextNormalizer.normalize(t): i for i, t in enumerate(self.terms_253)}

        meta = json.loads((FEAT_DIR / "q3_features_meta.json").read_text(encoding="utf-8"))
        self.wav_to_idx = {str(w): i for i, w in enumerate(meta["wav_files"])}
        self.n_frames = int(meta.get("n_frames", 64))

        a_npz = np.load(FEAT_DIR / "q3_audio_features.npz")
        self.pooled_all = a_npz["pooled"].astype(np.float32)
        self.frames_all = a_npz["frames"].astype(np.float32)

        t_npz = np.load(FEAT_DIR / "q3_text_features.npz")
        self.terms_253_emb = t_npz["terms_253"].astype(np.float32)

        self.scaler_path = FEAT_DIR / "q3_feature_scaler.npz"
        if self.scaler_path.is_file():
            sc = np.load(self.scaler_path)
            self.audio_mean = sc["audio_mean"].astype(np.float32)
            self.audio_std = sc["audio_std"].astype(np.float32)
            self.frame_mean = sc["frame_mean"].astype(np.float32)
            self.frame_std = sc["frame_std"].astype(np.float32)
            self.text_mean = sc["text_mean"].astype(np.float32)
            self.text_std = sc["text_std"].astype(np.float32)
        else:
            self.audio_mean = np.zeros((1, 384), dtype=np.float32)
            self.audio_std = np.ones((1, 384), dtype=np.float32)
            self.frame_mean = np.zeros((1, 1, 384), dtype=np.float32)
            self.frame_std = np.ones((1, 1, 384), dtype=np.float32)
            self.text_mean = np.zeros((1, 512), dtype=np.float32)
            self.text_std = np.ones((1, 512), dtype=np.float32)

        q3_info = json.loads(Q3_CONTRASTIVE_JSON.read_text(encoding="utf-8"))
        self.selected_arch = self._pick_arch(q3_info, arch_preference)
        ckpt_path = Path(q3_info["checkpoints"][self.selected_arch])

        if self.selected_arch == "CrossAttentionContrastiveModel":
            self.model: torch.nn.Module = CrossAttentionContrastiveModel(
                audio_in_dim=384, text_in_dim=512, shared_dim=256, num_heads=4
            )
            self.is_cross_attn = True
        else:
            self.model = AudioTextContrastiveModel(audio_in_dim=384, text_in_dim=512, shared_dim=256)
            self.is_cross_attn = False

        ckpt_obj = torch.load(ckpt_path, map_location="cpu")
        if isinstance(ckpt_obj, dict) and "state_dict" in ckpt_obj:
            self.model.load_state_dict(ckpt_obj["state_dict"])
            self.out_text_center = ckpt_obj.get("out_text_center")
            self.out_audio_center = ckpt_obj.get("out_audio_center")
        else:
            self.model.load_state_dict(ckpt_obj)
            self.out_text_center = None
            self.out_audio_center = None
        self.model.eval()

        # Precompute normalized/projected taxonomy term vectors once
        t_in = torch.tensor((self.terms_253_emb - self.text_mean) / self.text_std, dtype=torch.float32)
        self.t_in_253 = t_in
        with torch.no_grad():
            if not self.is_cross_attn:
                if self.out_text_center is not None:
                    raw_zp = self.model.text_proj.net(t_in) - torch.tensor(self.out_text_center, dtype=torch.float32)
                    self.z_terms_253 = F.normalize(raw_zp, p=2, dim=-1)
                else:
                    self.z_terms_253 = self.model.text_proj(t_in)
            else:
                self.z_terms_253 = None

        self._lazy_fe = None
        self._lazy_whisper = None
        self._adhoc_audio_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    @staticmethod
    def _pick_arch(q3_info: Dict[str, Any], preference: str) -> str:
        if preference in q3_info.get("checkpoints", {}):
            return preference
        ev = q3_info.get("eval_38_speakers_val_plus_test", {})
        candidates = ["CrossAttentionContrastiveModel", "E0_HardNeg_Reg", "E0_ProtoCE"]
        best_name = "CrossAttentionContrastiveModel"
        best_mrr = -1.0
        for name in candidates:
            if name in ev:
                mrr = float(ev[name]["setting_b_12_unseen_only"]["MRR"]["micro"])
                if mrr > best_mrr:
                    best_mrr = mrr
                    best_name = name
        return best_name

    def _extract_adhoc_audio(self, audio_path: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if audio_path in self._adhoc_audio_cache:
            return self._adhoc_audio_cache[audio_path]
        if not os.path.isfile(audio_path):
            return None
        if self._lazy_whisper is None:
            from transformers import WhisperFeatureExtractor, WhisperModel

            self._lazy_fe = WhisperFeatureExtractor.from_pretrained("openai/whisper-tiny", local_files_only=True)
            self._lazy_whisper = WhisperModel.from_pretrained("openai/whisper-tiny", local_files_only=True)
            self._lazy_whisper.eval()

        wav, sr = sf.read(audio_path)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != 16000 and len(wav) > 0:
            t_len = max(1, int(round(len(wav) * 16000.0 / float(sr))))
            wav = np.interp(
                np.linspace(0.0, 1.0, t_len, endpoint=False),
                np.linspace(0.0, 1.0, len(wav), endpoint=False),
                wav,
            )
        wav = wav.astype(np.float32)
        df_cnt = min(1500, max(self.n_frames, int(round((len(wav) / 16000.0) * 50.0))))
        inp = self._lazy_fe([wav], sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            enc = self._lazy_whisper.encoder(inp.input_features).last_hidden_state.numpy()[0, :df_cnt, :]
        pooled = enc.mean(axis=0).astype(np.float32)
        sample_idx = np.linspace(0, df_cnt - 1, self.n_frames).astype(int)
        frames = enc[sample_idx].astype(np.float32)
        self._adhoc_audio_cache[audio_path] = (pooled, frames)
        return pooled, frames

    def score_terms(self, audio_path: Optional[str], candidate_terms: Sequence[str]) -> Dict[str, float]:
        if not audio_path or not candidate_terms:
            return {}
        bname = os.path.basename(str(audio_path))
        if bname in self.wav_to_idx:
            idx = self.wav_to_idx[bname]
            pooled_raw = self.pooled_all[idx]
            frames_raw = self.frames_all[idx]
        else:
            adhoc = self._extract_adhoc_audio(str(audio_path))
            if adhoc is None:
                return {}
            pooled_raw, frames_raw = adhoc

        term_indices: List[int] = []
        valid_terms: List[str] = []
        for t in candidate_terms:
            if t in self.term_to_253:
                term_indices.append(self.term_to_253[t])
                valid_terms.append(t)
            else:
                nt = TextNormalizer.normalize(t)
                if nt in self.term_norm_to_253:
                    term_indices.append(self.term_norm_to_253[nt])
                    valid_terms.append(t)
        if not term_indices:
            return {}

        with torch.no_grad():
            if self.is_cross_attn:
                f_in = torch.tensor(
                    ((frames_raw[None, ...] - self.frame_mean) / self.frame_std),
                    dtype=torch.float32,
                )
                sims = self.model.score_candidates(f_in, self.t_in_253[term_indices])[0].numpy()
            else:
                a_in = torch.tensor(
                    ((pooled_raw[None, ...] - self.audio_mean) / self.audio_std),
                    dtype=torch.float32,
                )
                if self.out_audio_center is not None:
                    raw_za = self.model.audio_proj.net(a_in) - torch.tensor(self.out_audio_center, dtype=torch.float32)
                    za = F.normalize(raw_za, p=2, dim=-1)
                else:
                    za = self.model.audio_proj(a_in)
                zp = self.z_terms_253[term_indices]
                sims = (za @ zp.T)[0].numpy()

        return {t: round(float(s), 6) for t, s in zip(valid_terms, sims)}


def parse_gold_row_clean(row: pd.Series, tax: TaxonomyManager) -> List[TerminologyOccurrence]:
    """Parse gold_terms cleanly into canonical TerminologyOccurrences (empty list for corrupted empty rows)."""
    raw_terms = row.get("gold_terms")
    if pd.isna(raw_terms) or not str(raw_terms).strip():
        return []
    raw_cats = row.get("gold_categories")
    t_list = [t.strip() for t in str(raw_terms).split(";") if t.strip()]
    c_list = [c.strip() for c in str(raw_cats).split(";") if c.strip()] if pd.notna(raw_cats) else []
    out: List[TerminologyOccurrence] = []
    for i, t in enumerate(t_list):
        nt = TextNormalizer.normalize(t)
        canon = tax.normalized_terms.get(nt, t)
        cat = tax.get_category(canon)
        if cat == "Unassigned" and i < len(c_list) and c_list[i]:
            cat = c_list[i]
        out.append(TerminologyOccurrence(canon.lower(), cat))
    return out


def summarize_system(
    name: str,
    sys_type: str,
    refs: List[str],
    hyps: List[str],
    speaker_ids: List[str],
    gold_terms_list: List[List[TerminologyOccurrence]],
    b0_preds: List[List[TerminologyOccurrence]],
    preds: List[List[TerminologyOccurrence]],
    categories: List[str],
    cache_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    asr = ASRMetricsCalculator.evaluate_corpus(refs, hyps, speaker_ids)
    ev = TerminologyEvaluator.evaluate_corpus(gold_terms_list, preds, categories)
    safety = SafetyMetricsEvaluator.evaluate_comparative_safety(gold_terms_list, b0_preds, preds)
    term_m = ev["term_recognition"]
    e2e_m = ev["end_to_end_classification"]
    row = {
        "system": name,
        "type": sys_type,
        "corpus_wer_pct": round(asr["corpus_wer"] * 100.0, 2),
        "corpus_cer_pct": round(asr["corpus_cer"] * 100.0, 2),
        "term_prec_pct": round(term_m["precision"] * 100.0, 2),
        "term_recall_pct": round(term_m["recall"] * 100.0, 2),
        "term_f1_pct": round(term_m["f1_score"] * 100.0, 2),
        "e2e_f1_pct": round(e2e_m["f1_score"] * 100.0, 2),
        "category_macro_f1_pct": round(e2e_m["category_macro_f1"] * 100.0, 2),
        "harmful_corruptions": int(safety["overall_harmful_corruptions"]),
        "hcr_pct": round(safety["overall_harmful_correction_rate"] * 100.0, 2),
        "successful_corrections": int(safety["overall_successful_corrections"]),
        "csr_pct": round(safety["overall_correction_success_rate"] * 100.0, 2),
        "net_gain": int(safety["overall_net_gain"]),
        "cache_coverage": cache_stats,
    }
    return row


def run_acoustic_cache_backfill(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    b1_map: Dict[str, str],
    pho_map: Dict[str, str],
    tax: TaxonomyManager,
    scorer: AuditedWhisperTinyScorer,
    retriever: Optional[CachedContrastiveTermScorer],
    top_k_rerank: int = 2,
) -> Dict[str, Any]:
    """Backfill Whisper-Tiny logprobs across Val P + Test P + Test Hybrid B1 + Test Pho+P."""
    t0 = time.perf_counter()
    # Collect unique per-file batch sentences using threshold=0.0 so any later Val-Calibrated
    # EvidenceRanker weights never incur unexpected cache misses on top_k candidates.
    permissive_gen_full = ProposedSystemP(
        taxonomy=tax,
        acoustic_scorer=None,
        acceptance_threshold=0.0,
        threshold_single=0.0,
        enable_acoustic=False,
        enable_aliases=True,
        contrastive_retriever=retriever,
        top_k_rerank=top_k_rerank,
    )
    permissive_gen_zero = ProposedSystemP(
        taxonomy=tax,
        acoustic_scorer=None,
        acceptance_threshold=0.0,
        threshold_single=0.0,
        enable_acoustic=False,
        enable_aliases=False,
        contrastive_retriever=retriever,
        top_k_rerank=top_k_rerank,
    )

    def gather_hyps(system: ProposedSystemP, transcript: str) -> List[str]:
        if not transcript or pd.isna(transcript):
            return []
        out = system.process_utterance(str(transcript), audio_path=None)
        words = TextNormalizer.word_tokenize(str(transcript))
        texts: List[str] = [str(transcript)]
        seen_t: Set[str] = {str(transcript)}
        for sp in out["all_evaluated_spans"]:
            if not sp.candidate_term:
                continue
            if sp.lexical_sim >= 0.99 and sp.span_text.lower() == sp.candidate_term.lower():
                continue
            cand_sent = " ".join(words[: sp.start_token] + sp.candidate_term.split() + words[sp.end_token :])
            if cand_sent not in seen_t:
                seen_t.add(cand_sent)
                texts.append(cand_sent)
        return texts

    file_batches: Dict[str, List[str]] = {}

    def add_texts(wav_file: str, texts: List[str]) -> None:
        if not texts:
            return
        ap = canon_audio_path(wav_file)
        if not os.path.isfile(ap):
            return
        bucket = file_batches.setdefault(ap, [])
        existing = set(bucket)
        for txt in texts:
            if txt not in existing:
                existing.add(txt)
                bucket.append(txt)

    print(f"\n[Backfill] Collecting unique candidate hypotheses (top_k_rerank={top_k_rerank})...", flush=True)
    for _, r in val_df.iterrows():
        wf = str(r["wav_file"])
        b0 = str(r["asr_transcript"]) if pd.notna(r["asr_transcript"]) else ""
        add_texts(wf, gather_hyps(permissive_gen_full, b0))
        add_texts(wf, gather_hyps(permissive_gen_zero, b0))

    # Pre-populate Hybrid B1 gate-check hypotheses (orig_alt vs cand_norm) and gather both b1 & gated_b1
    hybrid_probe = HybridB1SelectiveGate(
        taxonomy=tax,
        acoustic_scorer=None,
        ranker=copy.deepcopy(permissive_gen_full.ranker),
        phonetic_verify_threshold=0.52,
        enable_aliases=True,
        enable_acoustic=False,
    )
    import difflib
    from collections import Counter as _Counter

    for _, r in test_df.iterrows():
        wf = str(r["wav_file"])
        b0 = str(r["asr_transcript"]) if pd.notna(r["asr_transcript"]) else ""
        b1 = b1_map.get(wf, "")
        pho = pho_map.get(wf, "")
        add_texts(wf, gather_hyps(permissive_gen_full, b0))
        add_texts(wf, gather_hyps(permissive_gen_zero, b0))
        add_texts(wf, gather_hyps(permissive_gen_full, pho))
        add_texts(wf, gather_hyps(permissive_gen_full, b1))
        if b1.strip():
            # Collect exact acoustic_delta pairs that HybridB1SelectiveGate queries
            b0_w = TextNormalizer.word_tokenize(b0)
            b1_w = TextNormalizer.word_tokenize(b1)
            b0_cnt = _Counter(t.term for t in hybrid_probe.exact_matcher.extract_terms(b0))
            ops = difflib.SequenceMatcher(None, b0_w, b1_w).get_opcodes()
            hyb_pairs: List[str] = []
            for b1_s, b1_e, canon in hybrid_probe._find_term_spans(b1_w):
                k = TextNormalizer.normalize(canon)
                if b0_cnt.get(k, 0) > 0:
                    b0_cnt[k] -= 1
                    continue
                al1, al2 = hybrid_probe._map_b1_span_to_b0(b1_s, b1_e, ops, len(b0_w), len(b1_w))
                hyb_pairs.append(" ".join(b1_w[:b1_s] + b0_w[al1:al2] + b1_w[b1_e:]))
                hyb_pairs.append(" ".join(b1_w[:b1_s] + canon.split() + b1_w[b1_e:]))
            add_texts(wf, hyb_pairs)
            gated_b1 = hybrid_probe.verify_and_refine(b0, b1, audio_path=None)["gated_b1_transcript"]
            if gated_b1 != b1:
                add_texts(wf, gather_hyps(permissive_gen_full, gated_b1))

    total_files = len(file_batches)
    total_unique_hyps = sum(len(v) for v in file_batches.values())
    uncached_hyps = sum(
        1 for ap, txts in file_batches.items() for txt in txts if (ap, txt) not in scorer._logprob_cache
    )
    print(
        f"[Backfill] Target: {total_files} WAVs | {total_unique_hyps} unique hyps | {uncached_hyps} uncached hyps",
        flush=True,
    )

    scorer.reset_cache_stats()
    sorted_files = sorted(file_batches.keys())
    for i, ap in enumerate(sorted_files, 1):
        scorer.compute_sentence_logprobs_batch(file_batches[ap], ap)
        if i % 25 == 0 or i == total_files:
            scorer.save_cache()
            elapsed = time.perf_counter() - t0
            print(
                f"  [{i}/{total_files}] elapsed={elapsed:.1f}s | cache_entries={len(scorer._logprob_cache)} | misses={scorer.cache_misses}",
                flush=True,
            )

    scorer.save_cache()

    # Final safety pass for Hybrid B1: capture any acoustic-veto gated_b1 spans into cache
    hybrid_live_probe = HybridB1SelectiveGate(
        taxonomy=tax,
        acoustic_scorer=scorer,
        ranker=copy.deepcopy(permissive_gen_full.ranker),
        phonetic_verify_threshold=0.52,
        enable_aliases=True,
        enable_acoustic=True,
    )
    hybrid_live_probe.system_p.contrastive_retriever = retriever
    hybrid_live_probe.system_p.top_k_rerank = top_k_rerank
    for _, r in test_df.iterrows():
        wf = str(r["wav_file"])
        b1 = b1_map.get(wf, "")
        if not b1.strip():
            continue
        b0 = str(r["asr_transcript"]) if pd.notna(r["asr_transcript"]) else ""
        ap = canon_audio_path(wf)
        if os.path.isfile(ap):
            _ = hybrid_live_probe.verify_and_refine(b0, b1, audio_path=ap)

    scorer.save_cache()
    elapsed_total = time.perf_counter() - t0
    return {
        "model": "Whisper-Tiny (39M) Acoustic Verifier (CTranslate2 int8)",
        "model_path": str(WHISPER_TINY_CT2_DIR),
        "cache_file": str(TINY_CACHE_PATH),
        "top_k_rerank": top_k_rerank,
        "files_processed": total_files,
        "unique_hypotheses_targeted": total_unique_hyps,
        "previously_uncached_hypotheses": uncached_hyps,
        "total_cache_entries": len(scorer._logprob_cache),
        "backfill_elapsed_sec": round(elapsed_total, 2),
    }


def calibrate_system_on_val(
    name: str,
    enable_aliases: bool,
    val_hyps: List[str],
    val_audio_paths: List[str],
    val_golds: List[List[TerminologyOccurrence]],
    val_preds_b0: List[List[TerminologyOccurrence]],
    categories: List[str],
    tax: TaxonomyManager,
    scorer: AuditedWhisperTinyScorer,
    retriever: Optional[CachedContrastiveTermScorer],
    top_k_rerank: int = 2,
) -> Dict[str, Any]:
    """Fit EvidenceRanker weights & sweep threshold strictly on validation split."""
    scorer.reset_cache_stats()
    sys_default = ProposedSystemP(
        taxonomy=tax,
        acoustic_scorer=scorer,
        enable_acoustic=True,
        enable_context=True,
        enable_phonetic=True,
        enable_gate=True,
        enable_aliases=enable_aliases,
        contrastive_retriever=retriever,
        w_contrastive=0.0,
        top_k_rerank=top_k_rerank,
    )

    feature_records: List[Dict[str, Any]] = []
    target_labels: List[int] = []
    val_outputs: List[Dict[str, Any]] = []

    for idx, hyp in enumerate(val_hyps):
        out = sys_default.process_utterance(hyp, audio_path=val_audio_paths[idx])
        val_outputs.append(out)
        gold_terms_set = {t.term for t in val_golds[idx]}
        for sp in out["all_evaluated_spans"]:
            if not sp.candidate_term or sp.method == "Exact_Match":
                continue
            label = 1 if TextNormalizer.normalize(sp.candidate_term) in gold_terms_set else 0
            feature_records.append(
                {
                    "lexical_sim": sp.lexical_sim,
                    "phonetic_sim": sp.phonetic_sim,
                    "acoustic_delta": sp.acoustic_delta,
                    "context_sim": sp.context_sim,
                    "margin": sp.margin,
                    "contrastive_sim": sp.contrastive_sim,
                }
            )
            target_labels.append(label)

    val_cache_stats = scorer.get_cache_stats()
    ranker = EvidenceRanker(
        threshold=0.50,
        threshold_single=0.62,
        enable_acoustic=True,
        enable_context=True,
        enable_phonetic=True,
        enable_gate=True,
    )
    if feature_records and len(set(target_labels)) > 1:
        ranker.fit_on_data(feature_records, target_labels)

    sweep_candidates = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
    sweep_rows: List[Dict[str, Any]] = []
    best_cfg: Optional[Dict[str, Any]] = None

    for th in sweep_candidates:
        th_single = min(0.92, round(th + 0.12, 2))
        cal_ranker = EvidenceRanker(
            weights=dict(ranker.weights),
            threshold=th,
            threshold_single=th_single,
            enable_acoustic=True,
            enable_context=True,
            enable_phonetic=True,
            enable_gate=True,
        )
        preds_val_th: List[List[TerminologyOccurrence]] = []
        for hyp, out in zip(val_hyps, val_outputs):
            n_words = len(TextNormalizer.word_tokenize(hyp))
            accepted = []
            for sp in out["all_evaluated_spans"]:
                _sc, pr = cal_ranker.score_candidate(
                    lexical_sim=sp.lexical_sim,
                    phonetic_sim=sp.phonetic_sim,
                    acoustic_delta=sp.acoustic_delta,
                    context_sim=sp.context_sim,
                    margin=sp.margin,
                    candidate_term=sp.candidate_term,
                    method=sp.method,
                    contrastive_sim=sp.contrastive_sim,
                )
                if sp.lexical_sim >= 0.99 and sp.span_text.lower() == (sp.candidate_term or "").lower():
                    pr = 1.0
                if cal_ranker.should_accept(pr, candidate_term=sp.candidate_term):
                    sp_c = copy.copy(sp)
                    sp_c.decision_score = round(pr, 4)
                    sp_c.accepted = True
                    accepted.append(sp_c)
            selected = solve_mwis_spans(accepted, n_words)
            preds_val_th.append([TerminologyOccurrence(s.candidate_term, s.category) for s in selected if s.candidate_term])

        ev_th = TerminologyEvaluator.evaluate_corpus(val_golds, preds_val_th, categories)
        saf_th = SafetyMetricsEvaluator.evaluate_comparative_safety(val_golds, val_preds_b0, preds_val_th)
        row_th = {
            "threshold": th,
            "threshold_single": th_single,
            "val_term_f1_pct": round(ev_th["term_recognition"]["f1_score"] * 100.0, 2),
            "val_e2e_f1_pct": round(ev_th["end_to_end_classification"]["f1_score"] * 100.0, 2),
            "val_cat_macro_f1_pct": round(ev_th["end_to_end_classification"]["category_macro_f1"] * 100.0, 2),
            "val_hcr_pct": round(saf_th["overall_harmful_correction_rate"] * 100.0, 2),
            "val_csr_pct": round(saf_th["overall_correction_success_rate"] * 100.0, 2),
            "val_net_gain": int(saf_th["overall_net_gain"]),
        }
        sweep_rows.append(row_th)
        if row_th["val_hcr_pct"] <= 10.0:
            if (
                best_cfg is None
                or row_th["val_term_f1_pct"] > best_cfg["val_term_f1_pct"]
                or (
                    row_th["val_term_f1_pct"] == best_cfg["val_term_f1_pct"]
                    and row_th["val_e2e_f1_pct"] > best_cfg["val_e2e_f1_pct"]
                )
            ):
                best_cfg = row_th

    if best_cfg is None:
        best_cfg = min(sweep_rows, key=lambda r: (r["val_hcr_pct"], -r["val_term_f1_pct"]))

    return {
        "name": name,
        "enable_aliases": enable_aliases,
        "val_n_utterances": len(val_hyps),
        "val_span_examples": len(feature_records),
        "val_span_positives": int(sum(target_labels)),
        "val_cache_stats": val_cache_stats,
        "learned_weights": {k: round(float(v), 4) for k, v in ranker.weights.items()},
        "selected_threshold": best_cfg["threshold"],
        "selected_threshold_single": best_cfg["threshold_single"],
        "best_val_metrics": best_cfg,
        "threshold_sweep": sweep_rows,
    }


def apply_holm_bonferroni(p_values: List[float]) -> List[float]:
    """Compute step-down Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        factor = m - rank
        val = min(1.0, p_val * factor)
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def clustered_bootstrap_two_sided(
    df_split: pd.DataFrame,
    refs: List[str],
    gold_terms_list: List[List[TerminologyOccurrence]],
    sys_outputs: Dict[str, Dict[str, Any]],
    pairs: List[Tuple[str, str, str]],
    n_resamples: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run two-sided speaker-clustered paired bootstrap (>= 1/(B+1)) + Holm-Bonferroni."""
    rng = np.random.RandomState(seed)
    speakers = df_split["speaker_id"].astype(str).tolist()
    unique_speakers = sorted(set(speakers))
    n_spk = len(unique_speakers)
    spk_to_indices = {s: [i for i, sp in enumerate(speakers) if sp == s] for s in unique_speakers}

    # Precompute utterance-level WER word edits & Term F1 counts per system
    row_wer: Dict[str, List[Tuple[int, int]]] = {}
    row_f1: Dict[str, List[Tuple[int, int, int]]] = {}

    for sys_key, out in sys_outputs.items():
        w_stats = []
        f_stats = []
        for idx, (ref, hyp) in enumerate(zip(refs, out["hyps"])):
            wer_p = ASRMetricsCalculator.evaluate_pair(ref, hyp)
            w_stats.append((int(wer_p["n_ref_words"]), int(wer_p["word_edits"])))

            m_occ = TerminologyEvaluator.match_utterance_occurrences(gold_terms_list[idx], out["preds"][idx])
            f_stats.append((int(m_occ["term_tp"]), int(m_occ["term_fp"]), int(m_occ["term_fn"])))
        row_wer[sys_key] = w_stats
        row_f1[sys_key] = f_stats

    boot_samples = [rng.choice(unique_speakers, size=n_spk, replace=True) for _ in range(n_resamples)]

    def eval_wer(w_list: List[Tuple[int, int]], indices: List[int]) -> float:
        tot_w = sum(w_list[i][0] for i in indices)
        tot_e = sum(w_list[i][1] for i in indices)
        return (tot_e / tot_w) if tot_w > 0 else 0.0

    def eval_f1(f_list: List[Tuple[int, int, int]], indices: List[int]) -> float:
        tp = sum(f_list[i][0] for i in indices)
        fp = sum(f_list[i][1] for i in indices)
        fn = sum(f_list[i][2] for i in indices)
        pr = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rc = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        return (2 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0

    all_idx = list(range(len(df_split)))
    boot_indices_list = [[i for spk in bs for i in spk_to_indices[spk]] for bs in boot_samples]

    f1_results = []
    wer_results = []
    f1_raw_ps = []
    wer_raw_ps = []

    for pair_id, cand_key, base_key in pairs:
        obs_f1_c = eval_f1(row_f1[cand_key], all_idx)
        obs_f1_b = eval_f1(row_f1[base_key], all_idx)
        obs_f1_diff = obs_f1_c - obs_f1_b  # positive = cand better

        f1_diffs = np.array(
            [eval_f1(row_f1[cand_key], b_idx) - eval_f1(row_f1[base_key], b_idx) for b_idx in boot_indices_list],
            dtype=float,
        )
        n_le = int(np.sum(f1_diffs <= 0.0))
        n_ge = int(np.sum(f1_diffs >= 0.0))
        p_f1_two = min(1.0, (2.0 * min(n_le, n_ge) + 1.0) / (n_resamples + 1.0))
        f1_raw_ps.append(p_f1_two)
        f1_results.append(
            {
                "comparison": pair_id,
                "cand_system": cand_key,
                "base_system": base_key,
                "cand_term_f1_pct": round(obs_f1_c * 100.0, 2),
                "base_term_f1_pct": round(obs_f1_b * 100.0, 2),
                "observed_delta_pct": round(obs_f1_diff * 100.0, 2),
                "ci_95_lower_pct": round(float(np.percentile(f1_diffs, 2.5)) * 100.0, 2),
                "ci_95_upper_pct": round(float(np.percentile(f1_diffs, 97.5)) * 100.0, 2),
                "two_sided_p_raw": round(p_f1_two, 6),
                "two_sided_p_floor": round(1.0 / (n_resamples + 1.0), 6),
            }
        )

        obs_wer_b = eval_wer(row_wer[base_key], all_idx)
        obs_wer_c = eval_wer(row_wer[cand_key], all_idx)
        obs_wer_red = obs_wer_b - obs_wer_c  # positive = cand reduces WER
        wer_diffs = np.array(
            [eval_wer(row_wer[base_key], b_idx) - eval_wer(row_wer[cand_key], b_idx) for b_idx in boot_indices_list],
            dtype=float,
        )
        w_le = int(np.sum(wer_diffs <= 0.0))
        w_ge = int(np.sum(wer_diffs >= 0.0))
        p_wer_two = min(1.0, (2.0 * min(w_le, w_ge) + 1.0) / (n_resamples + 1.0))
        wer_raw_ps.append(p_wer_two)
        wer_results.append(
            {
                "comparison": pair_id,
                "cand_system": cand_key,
                "base_system": base_key,
                "base_wer_pct": round(obs_wer_b * 100.0, 2),
                "cand_wer_pct": round(obs_wer_c * 100.0, 2),
                "observed_wer_reduction_pct": round(obs_wer_red * 100.0, 2),
                "ci_95_lower_pct": round(float(np.percentile(wer_diffs, 2.5)) * 100.0, 2),
                "ci_95_upper_pct": round(float(np.percentile(wer_diffs, 97.5)) * 100.0, 2),
                "two_sided_p_raw": round(p_wer_two, 6),
            }
        )

    f1_holm = apply_holm_bonferroni(f1_raw_ps)
    wer_holm = apply_holm_bonferroni(wer_raw_ps)
    for row, ph in zip(f1_results, f1_holm):
        row["two_sided_p_holm"] = round(ph, 6)
        row["significant_holm_005"] = bool(ph < 0.05)
    for row, ph in zip(wer_results, wer_holm):
        row["two_sided_p_holm"] = round(ph, 6)
        row["significant_holm_005"] = bool(ph < 0.05)

    return {
        "n_resamples": n_resamples,
        "n_speakers": n_spk,
        "p_value_floor": round(1.0 / (n_resamples + 1.0), 6),
        "term_f1_pairwise": f1_results,
        "wer_reduction_pairwise": wer_results,
    }


def evaluate_noterm_control(
    tax: TaxonomyManager,
    sys_p_default: ProposedSystemP,
    sys_p_zero_cal: ProposedSystemP,
    sys_p_full_cal: ProposedSystemP,
    hybrid_cal: HybridB1SelectiveGate,
    b3_corrector: NeuralErrorCorrector,
) -> Dict[str, Any]:
    """Evaluate zero-term false insertion rate on 100 clean Vietnamese sentences."""
    df_nt = pd.read_csv(NOTERM_PATH)
    refs = df_nt["sentence"].fillna("").astype(str).tolist()
    inputs = df_nt["raw_asr_input"].fillna("").astype(str).tolist()
    speakers = df_nt["speaker_id"].astype(str).tolist()
    exact_matcher = ExactMatchingBaseline(tax)
    fuzzy_matcher = LexicalFuzzyMatcher(tax)

    systems_eval: Dict[str, Dict[str, Any]] = {}

    def score_preds(name: str, out_hyps: List[str], out_preds: List[List[TerminologyOccurrence]]) -> Dict[str, Any]:
        asr = ASRMetricsCalculator.evaluate_corpus(refs, out_hyps, speakers)
        inserted_sents = [
            {
                "id": str(df_nt.iloc[i]["id"]),
                "input": inputs[i],
                "output": out_hyps[i],
                "inserted_terms": [t.term for t in out_preds[i]],
            }
            for i in range(len(df_nt))
            if len(out_preds[i]) > 0
        ]
        total_fp = sum(len(p) for p in out_preds)
        fir_pct = round(len(inserted_sents) / len(df_nt) * 100.0, 2)
        return {
            "system": name,
            "n_sentences": len(df_nt),
            "sentences_with_false_insertion": len(inserted_sents),
            "false_insertion_rate_pct": fir_pct,
            "total_inserted_terms": int(total_fp),
            "corpus_wer_pct": round(asr["corpus_wer"] * 100.0, 2),
            "corpus_cer_pct": round(asr["corpus_cer"] * 100.0, 2),
            "sample_false_insertions": inserted_sents[:10],
        }

    systems_eval["B0_Raw_Input"] = score_preds("B0_Raw_Input", inputs, [exact_matcher.extract_terms(x) for x in inputs])

    b2_hyps = list(inputs)
    b2_preds = [fuzzy_matcher.extract_terms(x) for x in inputs]
    systems_eval["B2_Lexical_Fuzzy"] = score_preds("B2_Lexical_Fuzzy", b2_hyps, b2_preds)

    b3_hyps = b3_corrector.correct_batch(inputs, batch_size=16)
    systems_eval["B3_T5_LoRA"] = score_preds("B3_T5_LoRA", b3_hyps, [exact_matcher.extract_terms(x) for x in b3_hyps])

    for label, sys_obj in [
        ("P_Default", sys_p_default),
        ("P_ZeroAlias_ValCal", sys_p_zero_cal),
        ("P_FullUnified_ValCal", sys_p_full_cal),
    ]:
        hyps, preds = [], []
        for x in inputs:
            res = sys_obj.process_utterance(x, audio_path=None)
            hyps.append(res["revised_transcript"])
            preds.append(res["predicted_terms"])
        systems_eval[label] = score_preds(label, hyps, preds)

    # Hybrid B1 self-check (without alternate B1 audio transcripts, b0 == b1 control)
    hyb_hyps, hyb_preds = [], []
    for x in inputs:
        res = hybrid_cal.verify_and_refine(x, x, audio_path=None)
        hyb_hyps.append(res["revised_transcript"])
        hyb_preds.append(res["predicted_terms"])
    systems_eval["Hybrid_ValCal_Control"] = score_preds("Hybrid_ValCal_Control", hyb_hyps, hyb_preds)

    return {
        "benchmark": "Q3 Benchmark C: 100 Clean Vietnamese No-Term Control Sentences",
        "dataset": str(NOTERM_PATH.name),
        "n_sentences": len(df_nt),
        "systems": systems_eval,
    }


def build_system_p(
    tax: TaxonomyManager,
    acoustic_scorer: Optional[AuditedWhisperTinyScorer],
    ranker: EvidenceRanker,
    enable_aliases: bool,
    enable_acoustic: bool,
    contrastive_retriever: Optional[CachedContrastiveTermScorer],
    top_k_rerank: int,
) -> ProposedSystemP:
    """Construct ProposedSystemP cleanly and attach a calibrated EvidenceRanker."""
    sys_obj = ProposedSystemP(
        taxonomy=tax,
        acoustic_scorer=acoustic_scorer,
        acceptance_threshold=ranker.threshold,
        threshold_single=ranker.threshold_single,
        enable_acoustic=enable_acoustic,
        enable_context=ranker.enable_context,
        enable_phonetic=ranker.enable_phonetic,
        enable_gate=ranker.enable_gate,
        enable_aliases=enable_aliases,
        contrastive_retriever=contrastive_retriever,
        w_contrastive=ranker.weights.get("w_contrastive", 0.0),
        top_k_rerank=top_k_rerank,
    )
    sys_obj.ranker = copy.deepcopy(ranker)
    return sys_obj


def run_latency_full_245(
    test_df: pd.DataFrame,
    tax: TaxonomyManager,
    b1_map: Dict[str, str],
    sys_p_fast: ProposedSystemP,
    sys_p_full_cached: ProposedSystemP,
    hybrid_cached: HybridB1SelectiveGate,
    b3_corrector: NeuralErrorCorrector,
    retriever: Optional[CachedContrastiveTermScorer],
    measure_uncached_acoustic: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Measure genuine CPU N=245 ASR (whisper_tiny_ct2) + post-processing + uncached acoustic RTF."""
    from faster_whisper import WhisperModel

    print("\n[Latency N=245] Loading whisper_tiny_ct2 (CPU int8) for genuine N=245 ASR + RTF profiling...", flush=True)
    asr_tiny = WhisperModel(str(WHISPER_TINY_CT2_DIR), device="cpu", compute_type="int8")
    fuzzy_matcher = LexicalFuzzyMatcher(tax)

    # Fresh uncached in-memory scorer (never reads or saves disk cache) to measure real cold acoustic cost
    uncached_scorer = (
        AuditedWhisperTinyScorer(
            model_size=str(WHISPER_TINY_CT2_DIR),
            device="cpu",
            compute_type="int8",
            cache_file=os.devnull,
        )
        if measure_uncached_acoustic
        else None
    )
    if uncached_scorer is not None:
        uncached_scorer.save_cache = lambda: None  # type: ignore[method-assign]
        uncached_scorer._logprob_cache.clear()
        uncached_scorer.whisper_model = asr_tiny
        uncached_scorer.tokenizer = asr_tiny.hf_tokenizer
        uncached_scorer.start_sequence = [
            uncached_scorer.tokenizer.token_to_id("<|startoftranscript|>"),
            uncached_scorer.tokenizer.token_to_id("<|vi|>"),
            uncached_scorer.tokenizer.token_to_id("<|transcribe|>"),
            uncached_scorer.tokenizer.token_to_id("<|notimestamps|>"),
        ]
        sys_p_uncached = build_system_p(
            tax=tax,
            acoustic_scorer=uncached_scorer,
            ranker=sys_p_full_cached.ranker,
            enable_aliases=True,
            enable_acoustic=True,
            contrastive_retriever=retriever,
            top_k_rerank=sys_p_full_cached.top_k_rerank,
        )
    else:
        sys_p_uncached = None

    rows = []
    t_all = time.perf_counter()
    for i, r in test_df.iterrows():
        rec_id = str(r["recording_id"])
        wf = str(r["wav_file"])
        ap = canon_audio_path(wf)
        b0_hyp = str(r["asr_transcript"]) if pd.notna(r["asr_transcript"]) else ""
        b1_hyp = b1_map.get(wf, "")

        info = sf.info(ap)
        dur_s = float(info.duration)

        # Real CPU Whisper-Tiny ASR timing
        ta0 = time.perf_counter()
        segs, _ = asr_tiny.transcribe(ap, language="vi", beam_size=1, vad_filter=False)
        _ = " ".join(s.text.strip() for s in segs)
        asr_tiny_ms = (time.perf_counter() - ta0) * 1000.0

        # B2
        tb2 = time.perf_counter()
        _ = fuzzy_matcher.extract_terms(b0_hyp)
        b2_ms = (time.perf_counter() - tb2) * 1000.0

        # B3-T5 single utterance
        tb3 = time.perf_counter()
        _ = b3_corrector.correct(b0_hyp)
        b3_ms = (time.perf_counter() - tb3) * 1000.0

        # P-Fast (Stage 2 + Context + Gate, acoustic disabled)
        res_fast = sys_p_fast.process_utterance(b0_hyp, audio_path=ap, return_timing=True)
        p_fast_ms = float(res_fast["timing"]["t_post_ms"])

        # P-Full Cached
        res_cached = sys_p_full_cached.process_utterance(b0_hyp, audio_path=ap, return_timing=True)
        p_cached_ms = float(res_cached["timing"]["t_post_ms"])

        # Hybrid Cached
        thy0 = time.perf_counter()
        _ = hybrid_cached.verify_and_refine(b0_hyp, b1_hyp, audio_path=ap)
        hybrid_ms = (time.perf_counter() - thy0) * 1000.0

        # P-Full Uncached (live cold Whisper-Tiny CT2 align timing)
        if sys_p_uncached is not None:
            uncached_scorer._logprob_cache.clear()
            res_unc = sys_p_uncached.process_utterance(b0_hyp, audio_path=ap, return_timing=True)
            p_uncached_ms = float(res_unc["timing"]["t_post_ms"])
            p_uncached_acoust_ms = float(res_unc["timing"]["t_acoust_ms"])
        else:
            p_uncached_ms = p_cached_ms
            p_uncached_acoust_ms = 0.0

        rows.append(
            {
                "recording_id": rec_id,
                "wav_file": wf,
                "audio_duration_s": round(dur_s, 3),
                "whisper_tiny_asr_ms": round(asr_tiny_ms, 2),
                "whisper_tiny_asr_rtf": round((asr_tiny_ms / 1000.0) / max(dur_s, 0.01), 4),
                "b2_post_ms": round(b2_ms, 2),
                "b3_t5_post_ms": round(b3_ms, 2),
                "p_fast_post_ms": round(p_fast_ms, 2),
                "p_fast_e2e_tiny_ms": round(asr_tiny_ms + p_fast_ms, 2),
                "p_fast_e2e_tiny_rtf": round(((asr_tiny_ms + p_fast_ms) / 1000.0) / max(dur_s, 0.01), 4),
                "p_full_cached_post_ms": round(p_cached_ms, 2),
                "p_full_uncached_acoust_ms": round(p_uncached_acoust_ms, 2),
                "p_full_uncached_post_ms": round(p_uncached_ms, 2),
                "p_full_uncached_e2e_tiny_ms": round(asr_tiny_ms + p_uncached_ms, 2),
                "p_full_uncached_e2e_tiny_rtf": round(((asr_tiny_ms + p_uncached_ms) / 1000.0) / max(dur_s, 0.01), 4),
                "hybrid_cached_post_ms": round(hybrid_ms, 2),
            }
        )
        if len(rows) % 50 == 0 or len(rows) == len(test_df):
            print(f"  [{len(rows)}/{len(test_df)}] elapsed={time.perf_counter() - t_all:.1f}s", flush=True)

    lat_df = pd.DataFrame(rows)
    lat_csv_path = BENCH_DIR / "latency_rtf_full_245.csv"
    lat_df.to_csv(lat_csv_path, index=False, encoding="utf-8")
    return lat_df, summarize_latency_df(lat_df, lat_csv_path, reused=False)


def summarize_latency_df(lat_df: pd.DataFrame, lat_csv_path: Path, reused: bool = False) -> Dict[str, Any]:
    """Summarize N=245 CPU ASR + post-processing + uncached acoustic latency metrics."""
    summary = {
        "n_recordings": int(len(lat_df)),
        "asr_engine_timed": "Whisper-Tiny (39M) CTranslate2 int8 on CPU (beam_size=1)",
        "acoustic_verifier_timed": "Whisper-Tiny (39M) CTranslate2 int8 on CPU (encode once + chunked align bsz<=16)",
        "mean_audio_duration_s": round(float(lat_df["audio_duration_s"].mean()), 2),
        "whisper_tiny_asr_mean_ms": round(float(lat_df["whisper_tiny_asr_ms"].mean()), 2),
        "whisper_tiny_asr_mean_rtf": round(float(lat_df["whisper_tiny_asr_rtf"].mean()), 4),
        "b2_post_mean_ms": round(float(lat_df["b2_post_ms"].mean()), 2),
        "b3_t5_post_mean_ms": round(float(lat_df["b3_t5_post_ms"].mean()), 2),
        "p_fast_post_mean_ms": round(float(lat_df["p_fast_post_ms"].mean()), 2),
        "p_fast_e2e_tiny_mean_rtf": round(float(lat_df["p_fast_e2e_tiny_rtf"].mean()), 4),
        "p_full_cached_post_mean_ms": round(float(lat_df["p_full_cached_post_ms"].mean()), 2),
        "p_full_uncached_acoust_mean_ms": round(float(lat_df["p_full_uncached_acoust_ms"].mean()), 2),
        "p_full_uncached_post_mean_ms": round(float(lat_df["p_full_uncached_post_ms"].mean()), 2),
        "p_full_uncached_e2e_tiny_mean_ms": round(float(lat_df["p_full_uncached_e2e_tiny_ms"].mean()), 2),
        "p_full_uncached_e2e_tiny_mean_rtf": round(float(lat_df["p_full_uncached_e2e_tiny_rtf"].mean()), 4),
        "p_full_uncached_e2e_tiny_p95_rtf": round(float(np.percentile(lat_df["p_full_uncached_e2e_tiny_rtf"], 95)), 4),
        "hybrid_cached_post_mean_ms": round(float(lat_df["hybrid_cached_post_ms"].mean()), 2),
        "csv_path": str(lat_csv_path),
    }
    if reused:
        summary["reused_existing_csv"] = True
    return summary


def run_longform_lecture_test(
    test_clean_df: pd.DataFrame,
    sys_p_full_cal: ProposedSystemP,
    tiny_cache_scorer: AuditedWhisperTinyScorer,
) -> Dict[str, Any]:
    """Concatenate 15 clean test WAVs into a multi-minute lecture clip and test LongFormLectureProcessor."""
    from faster_whisper import WhisperModel

    asr_tiny = tiny_cache_scorer.whisper_model or WhisperModel(str(WHISPER_TINY_CT2_DIR), device="cpu", compute_type="int8")
    selected_rows = test_clean_df.head(15).copy()

    waves: List[np.ndarray] = []
    silence = np.zeros(int(0.4 * 16000), dtype=np.float32)
    source_recs: List[str] = []
    gold_terms_expected: Set[str] = set()

    for _, r in selected_rows.iterrows():
        ap = canon_audio_path(str(r["wav_file"]))
        w, sr = sf.read(ap)
        if w.ndim > 1:
            w = w.mean(axis=1)
        if sr != 16000 and len(w) > 0:
            t_len = max(1, int(round(len(w) * 16000.0 / float(sr))))
            w = np.interp(np.linspace(0, 1, t_len, endpoint=False), np.linspace(0, 1, len(w), endpoint=False), w)
        waves.append(w.astype(np.float32))
        waves.append(silence)
        source_recs.append(str(r["recording_id"]))
        for t in str(r["gold_terms"]).split(";"):
            if t.strip():
                gold_terms_expected.add(TextNormalizer.normalize(t.strip()))

    concat_audio = np.concatenate(waves, axis=0)
    pcm16 = (np.clip(concat_audio, -1.0, 1.0) * 32767.0).astype(np.int16)

    # Isolated live acoustic scorer so we do not pollute disk cache with synthetic combined WAV keys
    live_long_scorer = AuditedWhisperTinyScorer(
        model_size=str(WHISPER_TINY_CT2_DIR),
        device="cpu",
        compute_type="int8",
        cache_file=os.devnull,
    )
    live_long_scorer.save_cache = lambda: None  # type: ignore[method-assign]
    live_long_scorer._logprob_cache.clear()
    live_long_scorer.whisper_model = asr_tiny
    live_long_scorer.tokenizer = asr_tiny.hf_tokenizer
    live_long_scorer.start_sequence = [
        live_long_scorer.tokenizer.token_to_id("<|startoftranscript|>"),
        live_long_scorer.tokenizer.token_to_id("<|vi|>"),
        live_long_scorer.tokenizer.token_to_id("<|transcribe|>"),
        live_long_scorer.tokenizer.token_to_id("<|notimestamps|>"),
    ]

    sys_long = build_system_p(
        tax=sys_p_full_cal.taxonomy,
        acoustic_scorer=live_long_scorer,
        ranker=sys_p_full_cal.ranker,
        enable_aliases=True,
        enable_acoustic=True,
        contrastive_retriever=sys_p_full_cal.contrastive_retriever,
        top_k_rerank=sys_p_full_cal.top_k_rerank,
    )

    class _TinyBeam1Wrapper:
        def __init__(self, wm):
            self.wm = wm

        def transcribe(self, chunk_samples, language="vi", beam_size=1, vad_filter=False):
            return self.wm.transcribe(chunk_samples, language="vi", beam_size=1, vad_filter=False)

    proc = LongFormLectureProcessor(
        asr_model=_TinyBeam1Wrapper(asr_tiny),
        system_p=sys_long,
        sample_rate=16000,
        min_chunk_sec=8.0,
        max_chunk_sec=25.0,
        overlap_sec=1.0,
        use_silero=False,
    )

    tmp_fd, tmp_wav_path = tempfile.mkstemp(prefix="liem_longform_", suffix=".wav")
    os.close(tmp_fd)
    try:
        with wave.open(tmp_wav_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm16.tobytes())

        t0 = time.perf_counter()
        res = proc.process_file(tmp_wav_path)
        elapsed_s = time.perf_counter() - t0
    finally:
        if os.path.exists(tmp_wav_path):
            os.unlink(tmp_wav_path)

    vtt_text = export_webvtt(res["chunks"])
    md_text = export_markdown_index(res)
    dur_s = float(res["total_duration_sec"])
    indexed_terms = sorted(res["term_index"].keys())
    recalled_gold = sorted(set(indexed_terms) & gold_terms_expected)

    return {
        "source_recordings": source_recs,
        "total_audio_duration_sec": dur_s,
        "elapsed_processing_sec": round(elapsed_s, 2),
        "longform_e2e_rtf": round(elapsed_s / max(dur_s, 0.01), 4),
        "total_chunks": len(res["chunks"]),
        "acoustic_batch_align_calls": live_long_scorer.batch_align_calls,
        "unique_indexed_terms": len(indexed_terms),
        "indexed_terms_list": indexed_terms,
        "gold_unique_terms_in_source_clips": len(gold_terms_expected),
        "gold_unique_terms_recalled_end_to_end": len(recalled_gold),
        "webvtt_nonempty": bool(vtt_text.strip()),
        "markdown_index_nonempty": bool(md_text.strip()),
        "chunk_summary": [
            {
                "chunk_id": c.chunk_id,
                "start_sec": round(c.start_sec, 2),
                "end_sec": round(c.end_sec, 2),
                "n_terms": len(c.terms),
                "terms": [t["term"] for t in c.terms],
            }
            for c in res["chunks"]
        ],
    }


def build_qualitative_errors(
    test_df: pd.DataFrame,
    refs: List[str],
    golds: List[List[TerminologyOccurrence]],
    outputs: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Curate concrete clean_gold wins/errors and corrupted empty-label row audits."""
    clean_wins = []
    clean_failures = []
    t5_degradations = []
    hybrid_veto_examples = []
    corrupted_rows = []

    for i, r in test_df.iterrows():
        rec_id = str(r["recording_id"])
        audit = str(r["audit_status"])
        gold_set = {t.term for t in golds[i]}
        b0_set = {t.term for t in outputs["B0"]["preds"][i]}
        b1_set = {t.term for t in outputs["B1"]["preds"][i]}
        p0_set = {t.term for t in outputs["P_ZeroAlias"]["preds"][i]}
        pf_set = {t.term for t in outputs["P_Full"]["preds"][i]}
        hy_set = {t.term for t in outputs["Hybrid"]["preds"][i]}
        b3_set = {t.term for t in outputs["B3_T5"]["preds"][i]}

        entry = {
            "recording_id": rec_id,
            "speaker_id": str(r["speaker_id"]),
            "audit_status": audit,
            "gold_terms": sorted(gold_set),
            "verbatim": refs[i],
            "b0_transcript": outputs["B0"]["hyps"][i],
            "b1_transcript": outputs["B1"]["hyps"][i],
            "b3_t5_transcript": outputs["B3_T5"]["hyps"][i],
            "p_zero_alias_transcript": outputs["P_ZeroAlias"]["hyps"][i],
            "p_full_transcript": outputs["P_Full"]["hyps"][i],
            "hybrid_transcript": outputs["Hybrid"]["hyps"][i],
            "pho_p_transcript": outputs["Pho_P"]["hyps"][i],
        }

        if audit == "corrupted_empty_label_excluded":
            entry["p_full_pred_terms"] = sorted(pf_set)
            entry["b1_pred_terms"] = sorted(b1_set)
            corrupted_rows.append(entry)
            continue

        if audit != "clean_gold":
            continue

        if len(gold_set & pf_set) > len(gold_set & b0_set) and (pf_set - gold_set) <= (b0_set - gold_set):
            if len(clean_wins) < 12:
                entry["p_zero_alias_rescued"] = sorted((gold_set & p0_set) - b0_set)
                entry["p_full_rescued"] = sorted((gold_set & pf_set) - b0_set)
                clean_wins.append(entry)

        if (pf_set - gold_set) - b0_set or (len(gold_set - pf_set) > 0 and len(clean_failures) < 12):
            if len(clean_failures) < 12:
                entry["p_full_false_positives"] = sorted(pf_set - gold_set)
                entry["p_full_missed"] = sorted(gold_set - pf_set)
                clean_failures.append(entry)

        if len(b3_set - gold_set) > 0 or (
            ASRMetricsCalculator.evaluate_pair(refs[i], outputs["B3_T5"]["hyps"][i])["word_edits"]
            > ASRMetricsCalculator.evaluate_pair(refs[i], outputs["B0"]["hyps"][i])["word_edits"] + 3
        ):
            if len(t5_degradations) < 10:
                t5_degradations.append(entry)

        if len(b1_set - gold_set) > len(hy_set - gold_set) and len(hybrid_veto_examples) < 10:
            entry["b1_hallucinated_vetoed"] = sorted((b1_set - gold_set) - (hy_set - gold_set))
            hybrid_veto_examples.append(entry)

    return {
        "clean_gold_wins": clean_wins,
        "clean_gold_failures_and_misses": clean_failures,
        "b3_t5_lora_degradations": t5_degradations,
        "hybrid_b1_veto_rescues": hybrid_veto_examples,
        "corrupted_empty_label_excluded_rows": corrupted_rows,
    }


def format_markdown_report(payload: Dict[str, Any]) -> str:
    lines = [
        "# Q3 Master Benchmark Report",
        "",
        f"- **Acoustic Verifier:** `{payload['acoustic_backfill']['model']}` (`encode` once + chunked `align` batch_size<=16, `top_k_rerank={payload['top_k_rerank']}`)",
        f"- **Acoustic Cache Entries:** `{payload['acoustic_backfill']['total_cache_entries']}` (`{payload['acoustic_backfill']['cache_file']}`)",
        f"- **Stage 2 Contrastive Retriever:** `{payload['stage2_contrastive_arch']}`",
        "",
        "## Validation Calibration (`val_clean`, N=304)",
        "",
        f"- **P (Zero-Alias) Learned Weights:** `{payload['calibration']['P_ZeroAlias']['learned_weights']}` (tau={payload['calibration']['P_ZeroAlias']['selected_threshold']}, val_cache_hit={payload['calibration']['P_ZeroAlias']['val_cache_stats']['query_hit_rate_pct']}%)",
        f"- **P (Full Unified) Learned Weights:** `{payload['calibration']['P_Full']['learned_weights']}` (tau={payload['calibration']['P_Full']['selected_threshold']}, val_cache_hit={payload['calibration']['P_Full']['val_cache_stats']['query_hit_rate_pct']}%)",
        "",
    ]

    for label, key in [("Audited `clean_gold` Test Set (N=235)", "test_clean_235"), ("Full Test Set (N=245)", "test_full_245")]:
        lines.extend([
            f"## {label}",
            "",
            "| System | WER (%) | CER (%) | Term F1 (%) | E2E F1 (%) | Cat Macro-F1 (%) | HCR (%) | CSR (%) | Net | Cache Hit (%) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in payload[key]["systems"]:
            cc = row.get("cache_coverage")
            hit_str = f"{cc['query_hit_rate_pct']:.2f}% (pair {cc['pair_hit_rate_pct']:.2f}%)" if cc else "-"
            lines.append(
                f"| {row['system']} | {row['corpus_wer_pct']:.2f} | {row['corpus_cer_pct']:.2f} | "
                f"{row['term_f1_pct']:.2f} | {row['e2e_f1_pct']:.2f} | {row['category_macro_f1_pct']:.2f} | "
                f"{row['hcr_pct']:.2f} ({row['harmful_corruptions']}) | {row['csr_pct']:.2f} ({row['successful_corrections']}) | "
                f"{row['net_gain']:+d} | {hit_str} |"
            )
        lines.append("")

        lines.extend([
            f"### Two-Sided Clustered Bootstrap + Holm-Bonferroni ({label})",
            "",
            "| Comparison | Term F1 Delta (%) | 95% CI | p_raw | p_holm | WER Red (%) | WER p_holm |",
            "|---|---:|---|---:|---:|---:|---:|",
        ])
        b_f1 = payload[key]["bootstrap"]["term_f1_pairwise"]
        b_wer = payload[key]["bootstrap"]["wer_reduction_pairwise"]
        for rf, rw in zip(b_f1, b_wer):
            lines.append(
                f"| {rf['comparison']} | {rf['observed_delta_pct']:+.2f} | "
                f"[{rf['ci_95_lower_pct']:+.2f}, {rf['ci_95_upper_pct']:+.2f}] | "
                f"{rf['two_sided_p_raw']:.6f} | {rf['two_sided_p_holm']:.6f} | "
                f"{rw['observed_wer_reduction_pct']:+.2f} | {rw['two_sided_p_holm']:.6f} |"
            )
        lines.append("")

    lat = payload["latency_n245_summary"]
    lines.extend([
        "## Full N=245 CPU Latency & RTF Summary",
        "",
        f"- Mean audio duration: `{lat['mean_audio_duration_s']}s`",
        f"- Whisper-Tiny CT2 int8 ASR mean: `{lat['whisper_tiny_asr_mean_ms']} ms` (`RTF={lat['whisper_tiny_asr_mean_rtf']}`)",
        f"- B2 mean post: `{lat['b2_post_mean_ms']} ms` | B3-T5 mean post: `{lat['b3_t5_post_mean_ms']} ms`",
        f"- P-Fast mean post: `{lat['p_fast_post_mean_ms']} ms` (`E2E Tiny RTF={lat['p_fast_e2e_tiny_mean_rtf']}`)",
        f"- P-Full (Cached) mean post: `{lat['p_full_cached_post_mean_ms']} ms` | Hybrid (Cached) mean post: `{lat['hybrid_cached_post_mean_ms']} ms`",
        f"- P-Full (Uncached Live Acoustic) mean post: `{lat['p_full_uncached_post_mean_ms']} ms` (`acoust={lat['p_full_uncached_acoust_mean_ms']} ms`, `E2E Tiny RTF={lat['p_full_uncached_e2e_tiny_mean_rtf']}`)",
        "",
        "## Long-Form Lecture Test",
        "",
        f"- Duration: `{payload['longform_lecture_eval']['total_audio_duration_sec']}s` | Chunks: `{payload['longform_lecture_eval']['total_chunks']}` | Elapsed: `{payload['longform_lecture_eval']['elapsed_processing_sec']}s` (`RTF={payload['longform_lecture_eval']['longform_e2e_rtf']}`)",
        f"- Unique Indexed Terms: `{payload['longform_lecture_eval']['unique_indexed_terms']}` | Gold Terms Recalled E2E: `{payload['longform_lecture_eval']['gold_unique_terms_recalled_end_to_end']}/{payload['longform_lecture_eval']['gold_unique_terms_in_source_clips']}`",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k-rerank", type=int, default=2)
    parser.add_argument("--skip-backfill", action="store_true")
    parser.add_argument("--reuse-latency-csv", action="store_true")
    parser.add_argument("--backfill-only", action="store_true")
    parser.add_argument("--no-latency-uncached", action="store_true")
    parser.add_argument("--contrastive-arch", type=str, default="auto")
    parser.add_argument("--bootstrap-iters", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_global = time.perf_counter()
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    removed_tmps = cleanup_temp_debug_files(BENCH_DIR)
    if removed_tmps:
        print(f"[Cleanup] Removed temp files: {removed_tmps}")

    tax = TaxonomyManager(str(TAXONOMY_PATH))
    categories = list(tax.categories.keys())
    exact_matcher = ExactMatchingBaseline(tax)
    fuzzy_matcher = LexicalFuzzyMatcher(tax)

    df = pd.read_csv(MANIFEST_PATH)
    val_full_df = df[df["split"] == "val"].copy().reset_index(drop=True)
    test_full_df = df[df["split"] == "test"].copy().reset_index(drop=True)

    b1_df = pd.read_csv(B1_CACHE_PATH)
    b1_map = dict(zip(b1_df["wav_file"].astype(str), b1_df["b1_transcript"].fillna("").astype(str)))
    pho_df = pd.read_csv(PHO_CACHE_PATH)
    pho_map = dict(zip(pho_df["wav_file"].astype(str), pho_df["phowhisper_transcript"].fillna("").astype(str)))

    retriever: Optional[CachedContrastiveTermScorer] = None
    if Q3_CONTRASTIVE_JSON.is_file() and (FEAT_DIR / "q3_audio_features.npz").is_file():
        retriever = CachedContrastiveTermScorer(tax, arch_preference=args.contrastive_arch)
        print(f"[Stage 2] Loaded contrastive retriever: {retriever.selected_arch}", flush=True)

    scorer = AuditedWhisperTinyScorer(
        model_size=str(WHISPER_TINY_CT2_DIR),
        device="cpu",
        compute_type="int8",
        cache_file=str(TINY_CACHE_PATH),
    )

    if not args.skip_backfill:
        backfill_info = run_acoustic_cache_backfill(
            val_df=val_full_df,
            test_df=test_full_df,
            b1_map=b1_map,
            pho_map=pho_map,
            tax=tax,
            scorer=scorer,
            retriever=retriever,
            top_k_rerank=args.top_k_rerank,
        )
    else:
        backfill_info = {
            "model": "Whisper-Tiny (39M) Acoustic Verifier (CTranslate2 int8)",
            "model_path": str(WHISPER_TINY_CT2_DIR),
            "cache_file": str(TINY_CACHE_PATH),
            "top_k_rerank": args.top_k_rerank,
            "total_cache_entries": len(scorer._logprob_cache),
            "skipped_backfill": True,
        }

    if args.backfill_only:
        print("[Backfill Only] Completed cleanly.")
        return

    # ------------------------------------------------------------------
    # STAGE 1: STRICT VALIDATION CALIBRATION (val_clean N=304)
    # ------------------------------------------------------------------
    val_clean_df = val_full_df[val_full_df["audit_status"] == "clean_gold"].copy().reset_index(drop=True)
    vc_hyps = val_clean_df["asr_transcript"].fillna("").astype(str).tolist()
    vc_paths = [canon_audio_path(wf) for wf in val_clean_df["wav_file"]]
    vc_golds = [parse_gold_row_clean(r, tax) for _, r in val_clean_df.iterrows()]
    vc_preds_b0 = [exact_matcher.extract_terms(h) for h in vc_hyps]

    cal_zero = calibrate_system_on_val(
        name="P_ZeroAlias",
        enable_aliases=False,
        val_hyps=vc_hyps,
        val_audio_paths=vc_paths,
        val_golds=vc_golds,
        val_preds_b0=vc_preds_b0,
        categories=categories,
        tax=tax,
        scorer=scorer,
        retriever=retriever,
        top_k_rerank=args.top_k_rerank,
    )
    cal_full = calibrate_system_on_val(
        name="P_Full",
        enable_aliases=True,
        val_hyps=vc_hyps,
        val_audio_paths=vc_paths,
        val_golds=vc_golds,
        val_preds_b0=vc_preds_b0,
        categories=categories,
        tax=tax,
        scorer=scorer,
        retriever=retriever,
        top_k_rerank=args.top_k_rerank,
    )
    scorer.save_cache()

    print("\n[Validation Calibration Summary (val_clean N=304)]", flush=True)
    print(f"  P_ZeroAlias -> weights={cal_zero['learned_weights']}, tau={cal_zero['selected_threshold']}, val_F1={cal_zero['best_val_metrics']['val_term_f1_pct']}%, HCR={cal_zero['best_val_metrics']['val_hcr_pct']}%, val_cache={cal_zero['val_cache_stats']['query_hit_rate_pct']}% (pair {cal_zero['val_cache_stats']['pair_hit_rate_pct']}%)")
    print(f"  P_Full      -> weights={cal_full['learned_weights']}, tau={cal_full['selected_threshold']}, val_F1={cal_full['best_val_metrics']['val_term_f1_pct']}%, HCR={cal_full['best_val_metrics']['val_hcr_pct']}%, val_cache={cal_full['val_cache_stats']['query_hit_rate_pct']}% (pair {cal_full['val_cache_stats']['pair_hit_rate_pct']}%)")

    # Instantiate Val-Calibrated systems
    ranker_zero = EvidenceRanker(
        weights=cal_zero["learned_weights"],
        threshold=cal_zero["selected_threshold"],
        threshold_single=cal_zero["selected_threshold_single"],
        enable_acoustic=True,
        enable_context=True,
        enable_phonetic=True,
        enable_gate=True,
    )
    ranker_full = EvidenceRanker(
        weights=cal_full["learned_weights"],
        threshold=cal_full["selected_threshold"],
        threshold_single=cal_full["selected_threshold_single"],
        enable_acoustic=True,
        enable_context=True,
        enable_phonetic=True,
        enable_gate=True,
    )

    sys_p_default = ProposedSystemP(
        taxonomy=tax,
        acoustic_scorer=scorer,
        enable_acoustic=True,
        enable_context=True,
        enable_phonetic=True,
        enable_gate=True,
        enable_aliases=True,
        top_k_rerank=args.top_k_rerank,
    )
    sys_p_zero_cal = build_system_p(
        tax=tax,
        acoustic_scorer=scorer,
        ranker=ranker_zero,
        enable_aliases=False,
        enable_acoustic=True,
        contrastive_retriever=retriever,
        top_k_rerank=args.top_k_rerank,
    )
    sys_p_full_cal = build_system_p(
        tax=tax,
        acoustic_scorer=scorer,
        ranker=ranker_full,
        enable_aliases=True,
        enable_acoustic=True,
        contrastive_retriever=retriever,
        top_k_rerank=args.top_k_rerank,
    )
    hybrid_cal = HybridB1SelectiveGate(
        taxonomy=tax,
        acoustic_scorer=scorer,
        ranker=copy.deepcopy(ranker_full),
        phonetic_verify_threshold=0.52,
        enable_aliases=True,
        enable_acoustic=True,
    )
    hybrid_cal.system_p.contrastive_retriever = retriever
    hybrid_cal.system_p.top_k_rerank = args.top_k_rerank

    # ------------------------------------------------------------------
    # STAGE 2: FULL 9-SYSTEM EVALUATION ON TEST (N=245 AND CLEAN N=235)
    # ------------------------------------------------------------------
    print("\n[Stage 2] Loading NeuralErrorCorrector (T5-LoRA) and running 9-system test inference...", flush=True)
    b3_corrector = NeuralErrorCorrector(
        model_dir=str(T5_LORA_DIR),
        base_model_name="google-t5/t5-small",
        device="cpu",
    )

    test_refs = test_full_df["verbatim_transcript"].fillna("").astype(str).tolist()
    test_speakers = test_full_df["speaker_id"].astype(str).tolist()
    test_wavs = test_full_df["wav_file"].astype(str).tolist()
    test_paths = [canon_audio_path(wf) for wf in test_wavs]
    test_golds = [parse_gold_row_clean(r, tax) for _, r in test_full_df.iterrows()]

    b0_hyps = test_full_df["asr_transcript"].fillna("").astype(str).tolist()
    b0_preds = [exact_matcher.extract_terms(h) for h in b0_hyps]

    pho_hyps = [pho_map[wf] for wf in test_wavs]
    pho_preds = [exact_matcher.extract_terms(h) for h in pho_hyps]

    b1_hyps = [b1_map[wf] for wf in test_wavs]
    b1_preds = [exact_matcher.extract_terms(h) for h in b1_hyps]

    b2_hyps = list(b0_hyps)
    b2_preds = [fuzzy_matcher.extract_terms(h) for h in b0_hyps]

    b3_hyps = b3_corrector.correct_batch(b0_hyps, batch_size=16)
    b3_preds = [exact_matcher.extract_terms(h) for h in b3_hyps]

    def run_acoustic_system(label: str, fn) -> Tuple[List[str], List[List[TerminologyOccurrence]], Dict[str, Any]]:
        scorer.reset_cache_stats()
        out_h, out_p = [], []
        for idx in range(len(test_full_df)):
            res = fn(idx)
            out_h.append(res["revised_transcript"])
            out_p.append(res["predicted_terms"])
        stats = scorer.get_cache_stats()
        print(f"  [{label}] query_hit={stats['query_hit_rate_pct']}% | pair_hit={stats['pair_hit_rate_pct']}% (misses={stats['cache_misses']})", flush=True)
        return out_h, out_p, stats

    pz_hyps, pz_preds, pz_cache = run_acoustic_system(
        "P_ZeroAlias",
        lambda i: sys_p_zero_cal.process_utterance(b0_hyps[i], audio_path=test_paths[i]),
    )
    pf_hyps, pf_preds, pf_cache = run_acoustic_system(
        "P_Full",
        lambda i: sys_p_full_cal.process_utterance(b0_hyps[i], audio_path=test_paths[i]),
    )
    hy_hyps, hy_preds, hy_cache = run_acoustic_system(
        "Hybrid_B1",
        lambda i: hybrid_cal.verify_and_refine(b0_hyps[i], b1_hyps[i], audio_path=test_paths[i]),
    )
    pp_hyps, pp_preds, pp_cache = run_acoustic_system(
        "Pho_Plus_P",
        lambda i: sys_p_full_cal.process_utterance(pho_hyps[i], audio_path=test_paths[i]),
    )
    scorer.save_cache()

    sys_outputs = {
        "B0": {"name": "B0: Whisper-Small", "type": "ASR Baseline", "hyps": b0_hyps, "preds": b0_preds, "cache": None},
        "B0_Pho": {"name": "B0-Pho: PhoWhisper-Small", "type": "Domain ASR Baseline", "hyps": pho_hyps, "preds": pho_preds, "cache": None},
        "B1": {"name": "B1: Whisper-Small + Glossary Prompting", "type": "Prompting Baseline", "hyps": b1_hyps, "preds": b1_preds, "cache": None},
        "B2": {"name": "B2: Lexical Fuzzy Matching", "type": "Lexical Baseline", "hyps": b2_hyps, "preds": b2_preds, "cache": None},
        "B3_T5": {"name": "B3-T5: NeuralErrorCorrector (T5-LoRA)", "type": "Neural Baseline", "hyps": b3_hyps, "preds": b3_preds, "cache": None},
        "P_ZeroAlias": {"name": "P (Zero-Alias, Val-Calibrated)", "type": "Proposed (Open-Vocab)", "hyps": pz_hyps, "preds": pz_preds, "cache": pz_cache},
        "P_Full": {"name": "P (Full Unified Stage 2->3, Val-Calibrated)", "type": "Proposed Full", "hyps": pf_hyps, "preds": pf_preds, "cache": pf_cache},
        "Hybrid": {"name": "Hybrid B1 + Selective Gate (Val-Calibrated)", "type": "Hybrid Proposed", "hyps": hy_hyps, "preds": hy_preds, "cache": hy_cache},
        "Pho_P": {"name": "PhoWhisper-Small + System P", "type": "Domain ASR + Proposed", "hyps": pp_hyps, "preds": pp_preds, "cache": pp_cache},
    }

    bootstrap_pairs = [
        ("P_Full vs B0", "P_Full", "B0"),
        ("P_Full vs B1", "P_Full", "B1"),
        ("P_Full vs B2", "P_Full", "B2"),
        ("P_Full vs B3_T5", "P_Full", "B3_T5"),
        ("P_ZeroAlias vs B0", "P_ZeroAlias", "B0"),
        ("Hybrid vs B0", "Hybrid", "B0"),
        ("Hybrid vs B1", "Hybrid", "B1"),
        ("Pho_P vs B0_Pho", "Pho_P", "B0_Pho"),
        ("Pho_P vs P_Full", "Pho_P", "P_Full"),
    ]

    def evaluate_subset(sub_indices: List[int], sub_df: pd.DataFrame) -> Dict[str, Any]:
        s_refs = [test_refs[i] for i in sub_indices]
        s_spks = [test_speakers[i] for i in sub_indices]
        s_golds = [test_golds[i] for i in sub_indices]
        s_b0_preds = [b0_preds[i] for i in sub_indices]
        sub_sys_rows = []
        sub_sys_outputs = {}
        for k, v in sys_outputs.items():
            sub_h = [v["hyps"][i] for i in sub_indices]
            sub_p = [v["preds"][i] for i in sub_indices]
            sub_sys_outputs[k] = {"hyps": sub_h, "preds": sub_p}
            sub_sys_rows.append(
                summarize_system(
                    name=v["name"],
                    sys_type=v["type"],
                    refs=s_refs,
                    hyps=sub_h,
                    speaker_ids=s_spks,
                    gold_terms_list=s_golds,
                    b0_preds=s_b0_preds,
                    preds=sub_p,
                    categories=categories,
                    cache_stats=v["cache"],
                )
            )
        boot = clustered_bootstrap_two_sided(
            df_split=sub_df.reset_index(drop=True),
            refs=s_refs,
            gold_terms_list=s_golds,
            sys_outputs=sub_sys_outputs,
            pairs=bootstrap_pairs,
            n_resamples=args.bootstrap_iters,
            seed=args.seed,
        )
        return {"n_utterances": len(sub_indices), "systems": sub_sys_rows, "bootstrap": boot}

    full_indices = list(range(len(test_full_df)))
    clean_mask = (test_full_df["audit_status"] == "clean_gold").tolist()
    clean_indices = [i for i, flag in enumerate(clean_mask) if flag]
    test_clean_df = test_full_df[test_full_df["audit_status"] == "clean_gold"].copy().reset_index(drop=True)

    eval_full_245 = evaluate_subset(full_indices, test_full_df)
    eval_clean_235 = evaluate_subset(clean_indices, test_clean_df)

    # ------------------------------------------------------------------
    # STAGE 3: LATENCY N=245, QUALITATIVE ERRORS, NO-TERM CONTROL, LONGFORM
    # ------------------------------------------------------------------
    sys_p_fast = build_system_p(
        tax=tax,
        acoustic_scorer=None,
        ranker=ranker_full,
        enable_aliases=True,
        enable_acoustic=False,
        contrastive_retriever=retriever,
        top_k_rerank=args.top_k_rerank,
    )
    lat_csv_path = BENCH_DIR / "latency_rtf_full_245.csv"
    if args.reuse_latency_csv and lat_csv_path.is_file():
        lat_df = pd.read_csv(lat_csv_path)
        assert len(lat_df) == len(test_full_df), f"Expected 245 rows, got {len(lat_df)}"
        lat_summary = summarize_latency_df(lat_df, lat_csv_path, reused=True)
    else:
        _, lat_summary = run_latency_full_245(
            test_df=test_full_df,
            tax=tax,
            b1_map=b1_map,
            sys_p_fast=sys_p_fast,
            sys_p_full_cached=sys_p_full_cal,
            hybrid_cached=hybrid_cal,
            b3_corrector=b3_corrector,
            retriever=retriever,
            measure_uncached_acoustic=not args.no_latency_uncached,
        )

    qual_payload = build_qualitative_errors(test_full_df, test_refs, test_golds, sys_outputs)
    qual_path = BENCH_DIR / "qualitative_error_analysis.json"
    qual_path.write_text(json.dumps(qual_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    noterm_payload = evaluate_noterm_control(
        tax=tax,
        sys_p_default=sys_p_default,
        sys_p_zero_cal=sys_p_zero_cal,
        sys_p_full_cal=sys_p_full_cal,
        hybrid_cal=hybrid_cal,
        b3_corrector=b3_corrector,
    )
    noterm_path = BENCH_DIR / "noterm_hallucination_eval.json"
    noterm_path.write_text(json.dumps(noterm_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n[Long-Form] Testing LongFormLectureProcessor on 15 concatenated held-out test WAVs...", flush=True)
    longform_eval = run_longform_lecture_test(test_clean_df, sys_p_full_cal, scorer)

    master_payload = {
        "benchmark": "Q3 Master Benchmark (Val-Calibrated Stage 2->3 Unified System P)",
        "source_dataset": str(MANIFEST_PATH.name),
        "taxonomy_terms_count": len(tax.canonical_terms),
        "top_k_rerank": args.top_k_rerank,
        "stage2_contrastive_arch": retriever.selected_arch if retriever else None,
        "acoustic_backfill": backfill_info,
        "calibration": {
            "P_ZeroAlias": cal_zero,
            "P_Full": cal_full,
        },
        "test_clean_235": eval_clean_235,
        "test_full_245": eval_full_245,
        "latency_n245_summary": lat_summary,
        "noterm_hallucination_summary": {k: {kk: vv for kk, vv in v.items() if kk != "sample_false_insertions"} for k, v in noterm_payload["systems"].items()},
        "longform_lecture_eval": longform_eval,
        "artifacts": {
            "master_json": str(BENCH_DIR / "q3_master_benchmark.json"),
            "master_md": str(BENCH_DIR / "q3_master_benchmark.md"),
            "latency_csv": str(BENCH_DIR / "latency_rtf_full_245.csv"),
            "qualitative_json": str(qual_path),
            "noterm_json": str(noterm_path),
            "acoustic_cache_whisper_tiny": str(TINY_CACHE_PATH),
        },
        "elapsed_total_sec": round(time.perf_counter() - t_global, 2),
    }

    master_json_path = BENCH_DIR / "q3_master_benchmark.json"
    master_md_path = BENCH_DIR / "q3_master_benchmark.md"
    master_json_path.write_text(json.dumps(master_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    master_md_path.write_text(format_markdown_report(master_payload), encoding="utf-8")

    print(f"\nSaved {master_json_path}")
    print(f"Saved {master_md_path}")
    print(f"Total elapsed: {master_payload['elapsed_total_sec']}s")


if __name__ == "__main__":
    main()
