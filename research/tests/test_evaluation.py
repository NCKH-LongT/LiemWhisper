"""Unit tests for TerminologyEvaluator, ASRMetricsCalculator, and SafetyMetricsEvaluator."""

import os
import sys

src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from liemwhisper.evaluation import (
    ASRMetricsCalculator,
    SafetyMetricsEvaluator,
    TerminologyEvaluator,
    TerminologyOccurrence,
)


def test_category_macro_f1_counts_missed_gold_fn_and_spurious_fp():
    """Ensures category_macro_f1 is strictly < 1.0 whenever gold terms are missed or falsely inserted."""
    cats = ["Testing Techniques", "Testware", "Quality and Metrics"]

    # Case 1: Perfect prediction -> macro F1 == 1.0
    gold_perfect = [
        [TerminologyOccurrence("Boundary Value Analysis", "Testing Techniques")],
        [TerminologyOccurrence("Bug Report", "Testware")],
    ]
    res_perfect = TerminologyEvaluator.evaluate_corpus(gold_perfect, gold_perfect, taxonomy_categories=cats)
    assert res_perfect["end_to_end_classification"]["category_macro_f1"] == 1.0

    # Case 2: Missed gold term in Testing Techniques (1 TP + 1 FN -> recall=0.5, F1=2/3)
    gold_miss = [
        [TerminologyOccurrence("Boundary Value Analysis", "Testing Techniques")],
        [TerminologyOccurrence("Equivalence Partitioning", "Testing Techniques")],
    ]
    pred_miss = [
        [TerminologyOccurrence("Boundary Value Analysis", "Testing Techniques")],
        [],
    ]
    res_miss = TerminologyEvaluator.evaluate_corpus(gold_miss, pred_miss, taxonomy_categories=cats)
    e2e_miss = res_miss["end_to_end_classification"]
    assert e2e_miss["category_macro_f1"] < 1.0
    assert abs(e2e_miss["category_macro_f1"] - (2.0 / 3.0)) < 1e-4
    assert e2e_miss["per_category"]["Testing Techniques"]["fn"] == 1
    assert e2e_miss["per_category"]["Testing Techniques"]["tp"] == 1

    # Case 3: Spurious FP inserted in a category with support=0 -> macro F1 < 1.0
    gold_fp = [
        [TerminologyOccurrence("Boundary Value Analysis", "Testing Techniques")],
        [],
    ]
    pred_fp = [
        [TerminologyOccurrence("Boundary Value Analysis", "Testing Techniques")],
        [TerminologyOccurrence("Bug Report", "Testware")],
    ]
    res_fp = TerminologyEvaluator.evaluate_corpus(gold_fp, pred_fp, taxonomy_categories=cats)
    e2e_fp = res_fp["end_to_end_classification"]
    assert e2e_fp["per_category"]["Testware"]["fp"] == 1
    assert e2e_fp["per_category"]["Testware"]["f1_score"] == 0.0
    assert abs(e2e_fp["category_macro_f1"] - 0.5) < 1e-5

    # Case 4: Category mismatch + FP + FN micro sum invariant
    gold_mix = [
        [
            TerminologyOccurrence("Boundary Value Analysis", "Testing Techniques"),
            TerminologyOccurrence("Severity", "Quality and Metrics"),
        ],
        [TerminologyOccurrence("Test Case", "Testware")],
    ]
    pred_mix = [
        [
            TerminologyOccurrence("Boundary Value Analysis", "Testware"),
            TerminologyOccurrence("Code Coverage", "Quality and Metrics"),
        ],
        [TerminologyOccurrence("Test Case", "Testware")],
    ]
    res_mix = TerminologyEvaluator.evaluate_corpus(gold_mix, pred_mix, taxonomy_categories=cats)
    e2e_mix = res_mix["end_to_end_classification"]
    per_cat = e2e_mix["per_category"]
    assert sum(v["tp"] for v in per_cat.values()) == e2e_mix["tp"]
    assert sum(v["fp"] for v in per_cat.values()) == e2e_mix["fp"]
    assert sum(v["fn"] for v in per_cat.values()) == e2e_mix["fn"]
    assert e2e_mix["category_macro_f1"] < 1.0


def test_asr_uncapped_wer_and_safety_metrics():
    """Verifies uncapped corpus WER (>1.0 allowed) and HCR/CSR/no-term hallucination calculation."""
    asr = ASRMetricsCalculator.evaluate_corpus(["hello"], ["a b c"])
    assert asr["corpus_wer"] == 3.0

    gold = [
        [TerminologyOccurrence("Unit Testing", "Testing Levels and Types")],
        [TerminologyOccurrence("Bug Report", "Testware")],
        [],
    ]
    base = [
        [TerminologyOccurrence("Unit Testing", "Testing Levels and Types")],
        [],
        [],
    ]
    cand = [
        [],  # harmful corruption on utterance 0
        [TerminologyOccurrence("Bug Report", "Testware")],  # successful correction on utterance 1
        [TerminologyOccurrence("Test Plan", "Testware")],  # no-term hallucination on utterance 2
    ]
    safety = SafetyMetricsEvaluator.evaluate_comparative_safety(gold, base, cand)
    assert safety["overall_harmful_corruptions"] == 2
    assert safety["term_bearing_harmful_corruptions"] == 1
    assert safety["overall_successful_corrections"] == 1
    assert safety["candidate_hallucination_count"] == 1
    assert safety["no_term_hallucination_rate"] == 1.0
