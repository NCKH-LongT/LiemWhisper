"""
Hybrid B1 Selective Gate & Validation-Calibrated EvidenceRanker Benchmark
=======================================================================
1. Calibrates ``EvidenceRanker`` strictly on the validation split (``val``, 308 recordings)
   with zero leakage from ``test`` (245 recordings). Uses cached teacher-forcing logprobs
   from ``Data/benchmark_results/acoustic_cache.json`` and reports exact cache coverage.
2. Sweeps decision thresholds on ``val`` only to maximize E2E Term-Category F1 under
   ``HCR <= 10.0%``.
3. Evaluates 5 systems on the locked ``test`` split (245 recordings, 18 speakers, 461 gold terms):
   - B0: Raw ASR + Exact Match
   - B1: Glossary-Prompted Whisper
   - P (Default Weights)
   - P (Val-Calibrated)
   - Hybrid B1 + Selective Gate (Val-Calibrated ranker + a priori phonetic gate 0.52)
4. Writes ``Data/benchmark_results/hybrid_calibration_benchmark.{json,md}``.
"""

import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
RESEARCH_DIR = THIS_DIR.parent
SRC_DIR = RESEARCH_DIR / "src"
REPO_ROOT = RESEARCH_DIR.parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent if (REPO_ROOT.parent / "Data").exists() else REPO_ROOT

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from liemwhisper.baselines import ExactMatchingBaseline, TaxonomyManager
from liemwhisper.candidate_ranking import EvidenceRanker, HybridB1SelectiveGate, ProposedSystemP
from liemwhisper.run_baselines_experiment import bootstrap_term_f1_significance
from liemwhisper.evaluation import (
    ASRMetricsCalculator,
    PairedBootstrapTester,
    SafetyMetricsEvaluator,
    TerminologyEvaluator,
    TerminologyOccurrence,
    TextNormalizer,
)

DATA_DIR = WORKSPACE_ROOT / "Data"
MANIFEST_PATH = DATA_DIR / "gold_with_asr_v1.csv"
TAXONOMY_PATH = RESEARCH_DIR / "taxonomy" / "glossary_taxonomy_v1.json"
if not TAXONOMY_PATH.exists():
    TAXONOMY_PATH = DATA_DIR / "glossary_taxonomy_v1.json"
B1_CACHE_PATH = DATA_DIR / "benchmark_results" / "asr_b1_glossary_prompting.csv"
ACOUSTIC_CACHE_PATH = DATA_DIR / "benchmark_results" / "acoustic_cache.json"
WAV_DIR = DATA_DIR / "wav_16k"
OUT_JSON = DATA_DIR / "benchmark_results" / "hybrid_calibration_benchmark.json"
OUT_MD = DATA_DIR / "benchmark_results" / "hybrid_calibration_benchmark.md"


class CacheOnlyAcousticScorer:
    """Offline acoustic scorer backed strictly by ``acoustic_cache.json``.

    Normalizes keys by ``(basename(path).lower(), text)`` so Windows drive-letter
    casing differences never cause cache misses, and returns ``0.0`` without
    initializing Whisper on CPU for uncached candidates.
    """

    def __init__(self, cache_path: Path):
        self.cache_path = cache_path
        self.cache: Dict[Tuple[str, str], float] = {}
        self.norm_cache: Dict[Tuple[str, str], float] = {}
        if cache_path.exists():
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            for key, val in raw.items():
                if "|||" not in key:
                    continue
                p_str, txt = key.split("|||", 1)
                bname = os.path.basename(p_str.replace("\\", "/")).lower()
                fval = float(val)
                self.cache[(bname, txt)] = fval
                nt = TextNormalizer.normalize(txt)
                self.norm_cache.setdefault((bname, nt), fval)
        self.reset_stats()

    def reset_stats(self) -> None:
        self.queries_total = 0
        self.orig_hits = 0
        self.cand_hits = 0
        self.pair_hits = 0
        self.fallback_misses = 0

    def _lookup(self, bname: str, text: str) -> Optional[float]:
        val = self.cache.get((bname, text))
        if val is not None:
            return val
        nt = TextNormalizer.normalize(text)
        return self.norm_cache.get((bname, nt))

    def load_model(self) -> None:
        return None

    def compute_acoustic_delta(self, orig_text: str, cand_text: str, audio_path: Optional[str]) -> float:
        self.queries_total += 1
        if not audio_path:
            self.fallback_misses += 1
            return 0.0
        bname = os.path.basename(str(audio_path).replace("\\", "/")).lower()
        ll_orig = self._lookup(bname, orig_text)
        ll_cand = self._lookup(bname, cand_text)
        if ll_orig is not None:
            self.orig_hits += 1
        if ll_cand is not None:
            self.cand_hits += 1
        if ll_orig is None or ll_cand is None or ll_orig <= -90.0 or ll_cand <= -90.0:
            self.fallback_misses += 1
            return 0.0
        self.pair_hits += 1
        return ll_cand - ll_orig

    def stats(self) -> Dict[str, Any]:
        cov = (self.pair_hits / self.queries_total * 100.0) if self.queries_total else 0.0
        return {
            "cache_entries": len(self.cache),
            "queries_total": self.queries_total,
            "orig_hits": self.orig_hits,
            "cand_hits": self.cand_hits,
            "pair_hits": self.pair_hits,
            "fallback_misses": self.fallback_misses,
            "pair_hit_rate_pct": round(cov, 2),
        }


def parse_gold_row(row: pd.Series) -> List[TerminologyOccurrence]:
    raw_terms = row.get("gold_terms")
    raw_cats = row.get("gold_categories")
    if pd.notna(raw_terms) and str(raw_terms).strip():
        t_list = [t.strip() for t in str(raw_terms).split(";") if t.strip()]
        c_list = [c.strip() for c in str(raw_cats).split(";") if c.strip()] if pd.notna(raw_cats) else []
        res = []
        for i, t in enumerate(t_list):
            c = c_list[i] if i < len(c_list) else "Unassigned"
            res.append(TerminologyOccurrence(t, c))
        return res
    cat = str(row.get("primary_category_hint", "Unassigned"))
    raw = row.get("target_terms_hint", "")
    return TerminologyEvaluator.parse_term_list(raw, cat)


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
) -> Dict[str, Any]:
    asr = ASRMetricsCalculator.evaluate_corpus(refs, hyps, speaker_ids)
    ev = TerminologyEvaluator.evaluate_corpus(gold_terms_list, preds, categories)
    safety = SafetyMetricsEvaluator.evaluate_comparative_safety(gold_terms_list, b0_preds, preds)
    term_m = ev["term_recognition"]
    e2e_m = ev["end_to_end_classification"]
    return {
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
    }


def main() -> None:
    tax = TaxonomyManager(str(TAXONOMY_PATH))
    categories = list(tax.categories.keys())
    exact_matcher = ExactMatchingBaseline(tax)

    df = pd.read_csv(MANIFEST_PATH)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    b1_df = pd.read_csv(B1_CACHE_PATH)
    b1_map = dict(zip(b1_df["wav_file"].astype(str), b1_df["b1_transcript"].fillna("").astype(str)))

    val_refs = val_df["verbatim_transcript"].fillna("").astype(str).tolist()
    val_hyps_b0 = val_df["asr_transcript"].fillna("").astype(str).tolist()
    val_speakers = val_df["speaker_id"].astype(str).tolist()
    val_golds = [parse_gold_row(r) for _, r in val_df.iterrows()]
    val_preds_b0 = [exact_matcher.extract_terms(h) for h in val_hyps_b0]
    val_audio_paths = [str(WAV_DIR / wf) for wf in val_df["wav_file"].astype(str)]

    # ------------------------------------------------------------------
    # STAGE 1: STRICT VALIDATION-ONLY CALIBRATION (308 RECORDINGS)
    # ------------------------------------------------------------------
    scorer = CacheOnlyAcousticScorer(ACOUSTIC_CACHE_PATH)
    scorer.reset_stats()

    val_sys_default = ProposedSystemP(
        taxonomy=tax,
        acoustic_scorer=scorer,
        enable_acoustic=True,
        enable_context=True,
        enable_phonetic=True,
        enable_gate=True,
        enable_aliases=True,
    )

    feature_records: List[Dict[str, Any]] = []
    target_labels: List[int] = []
    val_utterance_outputs = []

    for idx, hyp in enumerate(val_hyps_b0):
        out = val_sys_default.process_utterance(hyp, audio_path=val_audio_paths[idx])
        val_utterance_outputs.append(out)
        gold_terms_set = {t.term for t in val_golds[idx]}
        for sp in out["all_evaluated_spans"]:
            if not sp.candidate_term:
                continue
            if sp.method == "Exact_Match":
                continue
            label = 1 if TextNormalizer.normalize(sp.candidate_term) in gold_terms_set else 0
            feature_records.append({
                "lexical_sim": sp.lexical_sim,
                "phonetic_sim": sp.phonetic_sim,
                "acoustic_delta": sp.acoustic_delta,
                "context_sim": sp.context_sim,
                "margin": sp.margin,
            })
            target_labels.append(label)

    val_cache_stats = scorer.stats()
    val_b0_eval = TerminologyEvaluator.evaluate_corpus(val_golds, val_preds_b0, categories)

    calibrated_ranker = EvidenceRanker(
        threshold=0.50,
        threshold_single=0.62,
        enable_acoustic=True,
        enable_context=True,
        enable_phonetic=True,
        enable_gate=True,
    )
    if feature_records and len(set(target_labels)) > 1:
        calibrated_ranker.fit_on_data(feature_records, target_labels)
        if val_cache_stats["pair_hits"] == 0:
            calibrated_ranker.weights["w_acoust"] = 1.5

    # Threshold sweep strictly on validation spans
    from liemwhisper.candidate_ranking import solve_mwis_spans

    sweep_candidates = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
    val_sweep_results: List[Dict[str, Any]] = []
    best_cfg: Optional[Dict[str, Any]] = None

    for th in sweep_candidates:
        th_single = min(0.92, round(th + 0.12, 2))
        cal_eval_ranker = EvidenceRanker(
            weights=dict(calibrated_ranker.weights),
            threshold=th,
            threshold_single=th_single,
            enable_acoustic=True,
            enable_context=True,
            enable_phonetic=True,
            enable_gate=True,
        )
        preds_val_th: List[List[TerminologyOccurrence]] = []
        for hyp, out in zip(val_hyps_b0, val_utterance_outputs):
            words = TextNormalizer.word_tokenize(hyp)
            n_words = len(words)
            accepted = []
            for sp in out["all_evaluated_spans"]:
                _sc, pr = cal_eval_ranker.score_candidate(
                    lexical_sim=sp.lexical_sim,
                    phonetic_sim=sp.phonetic_sim,
                    acoustic_delta=sp.acoustic_delta,
                    context_sim=sp.context_sim,
                    margin=sp.margin,
                    candidate_term=sp.candidate_term,
                    method=sp.method,
                )
                if sp.lexical_sim >= 0.99 and sp.span_text.lower() == (sp.candidate_term or "").lower():
                    pr = 1.0
                if cal_eval_ranker.should_accept(pr, candidate_term=sp.candidate_term):
                    sp_copy = copy.copy(sp)
                    sp_copy.decision_score = round(pr, 4)
                    sp_copy.accepted = True
                    accepted.append(sp_copy)
            selected = solve_mwis_spans(accepted, n_words)
            preds_val_th.append([
                TerminologyOccurrence(s.candidate_term, s.category) for s in selected if s.candidate_term
            ])

        ev_th = TerminologyEvaluator.evaluate_corpus(val_golds, preds_val_th, categories)
        saf_th = SafetyMetricsEvaluator.evaluate_comparative_safety(val_golds, val_preds_b0, preds_val_th)
        row_th = {
            "threshold": th,
            "threshold_single": th_single,
            "val_term_f1_pct": round(ev_th["term_recognition"]["f1_score"] * 100.0, 2),
            "val_e2e_f1_pct": round(ev_th["end_to_end_classification"]["f1_score"] * 100.0, 2),
            "val_hcr_pct": round(saf_th["overall_harmful_correction_rate"] * 100.0, 2),
            "val_csr_pct": round(saf_th["overall_correction_success_rate"] * 100.0, 2),
            "val_net_gain": int(saf_th["overall_net_gain"]),
        }
        val_sweep_results.append(row_th)

    feasible = [r for r in val_sweep_results if r["val_hcr_pct"] <= 10.0]
    if feasible:
        best_cfg = max(feasible, key=lambda r: (r["val_e2e_f1_pct"], -r["val_hcr_pct"]))
    else:
        best_cfg = min(val_sweep_results, key=lambda r: (r["val_hcr_pct"], -r["val_e2e_f1_pct"]))

    calibrated_ranker.threshold = best_cfg["threshold"]
    calibrated_ranker.threshold_single = best_cfg["threshold_single"]

    # ------------------------------------------------------------------
    # STAGE 2: LOCKED TEST SPLIT EVALUATION (245 RECORDINGS, 461 TERMS)
    # ------------------------------------------------------------------
    test_refs = test_df["verbatim_transcript"].fillna("").astype(str).tolist()
    test_hyps_b0 = test_df["asr_transcript"].fillna("").astype(str).tolist()
    test_speakers = test_df["speaker_id"].astype(str).tolist()
    test_golds = [parse_gold_row(r) for _, r in test_df.iterrows()]
    test_audio_paths = [str(WAV_DIR / wf) for wf in test_df["wav_file"].astype(str)]
    test_hyps_b1 = [b1_map[wf] for wf in test_df["wav_file"].astype(str)]

    test_preds_b0 = [exact_matcher.extract_terms(h) for h in test_hyps_b0]
    test_preds_b1 = [exact_matcher.extract_terms(h) for h in test_hyps_b1]

    # 3. P (Default Weights)
    scorer.reset_stats()
    sys_p_default = ProposedSystemP(
        taxonomy=tax,
        acoustic_scorer=scorer,
        enable_acoustic=True,
        enable_context=True,
        enable_phonetic=True,
        enable_gate=True,
        enable_aliases=True,
    )
    p_def_hyps, p_def_preds = [], []
    t0 = time.perf_counter()
    for hyp, ap in zip(test_hyps_b0, test_audio_paths):
        res = sys_p_default.process_utterance(hyp, audio_path=ap)
        p_def_hyps.append(res["revised_transcript"])
        p_def_preds.append(res["predicted_terms"])
    t_p_def = time.perf_counter() - t0
    test_cache_p_def = scorer.stats()

    # 4. P (Val-Calibrated)
    scorer.reset_stats()
    sys_p_cal = ProposedSystemP(
        taxonomy=tax,
        acoustic_scorer=scorer,
        enable_acoustic=True,
        enable_context=True,
        enable_phonetic=True,
        enable_gate=True,
        enable_aliases=True,
    )
    sys_p_cal.ranker = copy.deepcopy(calibrated_ranker)
    p_cal_hyps, p_cal_preds = [], []
    t0 = time.perf_counter()
    for hyp, ap in zip(test_hyps_b0, test_audio_paths):
        res = sys_p_cal.process_utterance(hyp, audio_path=ap)
        p_cal_hyps.append(res["revised_transcript"])
        p_cal_preds.append(res["predicted_terms"])
    t_p_cal = time.perf_counter() - t0
    test_cache_p_cal = scorer.stats()

    # 5. Hybrid B1 + Selective Gate (Val-Calibrated + threshold=0.52)
    scorer.reset_stats()
    hybrid_gate = HybridB1SelectiveGate(
        taxonomy=tax,
        acoustic_scorer=scorer,
        ranker=copy.deepcopy(calibrated_ranker),
        phonetic_verify_threshold=0.52,
        enable_aliases=True,
        enable_acoustic=True,
    )
    hyb_hyps, hyb_preds = [], []
    total_vetoed = 0
    total_verified = 0
    t0 = time.perf_counter()
    for b0_h, b1_h, ap in zip(test_hyps_b0, test_hyps_b1, test_audio_paths):
        res = hybrid_gate.verify_and_refine(b0_h, b1_h, audio_path=ap)
        hyb_hyps.append(res["revised_transcript"])
        hyb_preds.append(res["predicted_terms"])
        total_vetoed += len(res["vetoed_b1_terms"])
        total_verified += len(res["verified_b1_terms"])
    t_hyb = time.perf_counter() - t0
    test_cache_hybrid = scorer.stats()

    results_table = [
        summarize_system("B0: Raw ASR + Exact Match", "Baseline", test_refs, test_hyps_b0, test_speakers, test_golds, test_preds_b0, test_preds_b0, categories),
        summarize_system("B1: Glossary-Prompted Whisper", "Baseline", test_refs, test_hyps_b1, test_speakers, test_golds, test_preds_b0, test_preds_b1, categories),
        summarize_system("P (Default Weights)", "Proposed", test_refs, p_def_hyps, test_speakers, test_golds, test_preds_b0, p_def_preds, categories),
        summarize_system("P (Val-Calibrated)", "Proposed", test_refs, p_cal_hyps, test_speakers, test_golds, test_preds_b0, p_cal_preds, categories),
        summarize_system("Hybrid B1 + Selective Gate", "Proposed", test_refs, hyb_hyps, test_speakers, test_golds, test_preds_b0, hyb_preds, categories),
    ]

    sig_hyb_vs_b0 = bootstrap_term_f1_significance(test_df, test_golds, test_preds_b0, hyb_preds)
    sig_hyb_vs_b1 = bootstrap_term_f1_significance(test_df, test_golds, test_preds_b1, hyb_preds)
    sig_pcal_vs_pdef = bootstrap_term_f1_significance(test_df, test_golds, p_def_preds, p_cal_preds)
    wer_df = pd.DataFrame({
        "speaker_id": test_speakers,
        "ref": test_refs,
        "b0": test_hyps_b0,
        "b1": test_hyps_b1,
        "hybrid": hyb_hyps,
    })
    sig_wer_hyb_vs_b0 = PairedBootstrapTester.test_wer_difference(wer_df, "ref", "b0", "hybrid")
    sig_wer_hyb_vs_b1 = PairedBootstrapTester.test_wer_difference(wer_df, "ref", "b1", "hybrid")

    payload = {
        "splits": {
            "val_recordings": len(val_df),
            "val_speakers": int(val_df["speaker_id"].nunique()),
            "val_b0_e2e_f1_pct": round(val_b0_eval["end_to_end_classification"]["f1_score"] * 100.0, 2),
            "test_recordings": len(test_df),
            "test_speakers": int(test_df["speaker_id"].nunique()),
            "test_gold_terms": int(sum(len(g) for g in test_golds)),
        },
        "calibration_val_only": {
            "non_exact_span_samples": len(feature_records),
            "positive_labels": int(sum(target_labels)),
            "negative_labels": int(len(target_labels) - sum(target_labels)),
            "val_acoustic_cache_stats": val_cache_stats,
            "calibrated_weights": calibrated_ranker.weights,
            "selected_threshold": best_cfg["threshold"],
            "selected_threshold_single": best_cfg["threshold_single"],
            "val_threshold_sweep": val_sweep_results,
        },
        "test_acoustic_cache_coverage": {
            "p_default": test_cache_p_def,
            "p_val_calibrated": test_cache_p_cal,
            "hybrid_b1_gate": test_cache_hybrid,
        },
        "hybrid_gate_decisions_test": {
            "verified_b1_terms_kept": total_verified,
            "hallucinated_b1_terms_vetoed": total_vetoed,
            "phonetic_verify_threshold": 0.52,
        },
        "runtime_sec": {
            "p_default": round(t_p_def, 3),
            "p_val_calibrated": round(t_p_cal, 3),
            "hybrid_b1_gate": round(t_hyb, 3),
        },
        "test_benchmark": results_table,
        "paired_bootstrap": {
            "hybrid_vs_b0_f1": sig_hyb_vs_b0,
            "hybrid_vs_b1_f1": sig_hyb_vs_b1,
            "p_cal_vs_p_def_f1": sig_pcal_vs_pdef,
            "hybrid_vs_b0_wer": sig_wer_hyb_vs_b0,
            "hybrid_vs_b1_wer": sig_wer_hyb_vs_b1,
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "# Hybrid B1 Selective Gate & Val-Calibrated Benchmark (Locked Test Split)",
        "",
        f"- **Validation Calibration Split**: {len(val_df)} recordings ({int(val_df['speaker_id'].nunique())} speakers), zero test data touched",
        f"- **Locked Test Split**: {len(test_df)} recordings ({int(test_df['speaker_id'].nunique())} speakers), {sum(len(g) for g in test_golds)} gold terms",
        f"- **Val Acoustic Cache Hits**: {val_cache_stats['pair_hits']}/{val_cache_stats['queries_total']} ({val_cache_stats['pair_hit_rate_pct']}%)",
        f"- **Test Acoustic Cache Hits (P Default / P Val-Cal / Hybrid)**: "
        f"{test_cache_p_def['pair_hits']}/{test_cache_p_def['queries_total']} ({test_cache_p_def['pair_hit_rate_pct']}%) / "
        f"{test_cache_p_cal['pair_hits']}/{test_cache_p_cal['queries_total']} ({test_cache_p_cal['pair_hit_rate_pct']}%) / "
        f"{test_cache_hybrid['pair_hits']}/{test_cache_hybrid['queries_total']} ({test_cache_hybrid['pair_hit_rate_pct']}%)",
        f"- **Val-Selected Thresholds**: `threshold={best_cfg['threshold']}`, `threshold_single={best_cfg['threshold_single']}`",
        f"- **Hybrid B1 Gate Decisions on Test**: kept `{total_verified}` grounded B1 terms, vetoed `{total_vetoed}` ungrounded B1 hallucinations",
        "",
        "| System | Type | Corpus WER (%) | Corpus CER (%) | Term Prec (%) | Term Rec (%) | Term F1 (%) | E2E Term-Cat F1 (%) | HCR (%) | CSR (%) | Net Gain |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results_table:
        md_lines.append(
            f"| {r['system']} | {r['type']} | {r['corpus_wer_pct']:.2f}% | {r['corpus_cer_pct']:.2f}% | "
            f"{r['term_prec_pct']:.2f}% | {r['term_recall_pct']:.2f}% | {r['term_f1_pct']:.2f}% | "
            f"{r['e2e_f1_pct']:.2f}% | {r['hcr_pct']:.2f}% | {r['csr_pct']:.2f}% | {r['net_gain']:+d} |"
        )
    md_lines.extend([
        "",
        "## Val-Calibrated EvidenceRanker Weights",
        "",
        "```json",
        json.dumps(calibrated_ranker.weights, indent=2),
        "```",
    ])
    OUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(OUT_MD.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
