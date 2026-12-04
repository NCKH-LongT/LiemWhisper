"""
Unit Test Suite for LiemWhisper Proposed Method P (Candidate Ranking Engine)
=============================================================================
Validates:
1. Phonetic skeleton extraction and token alignment similarity
2. Contextual compatibility scoring against ISTQB CTFL definitions
3. Candidate generator multi-span extraction and pruning
4. Evidence ranker decision gate and thresholding
5. End-to-end ProposedSystemP processing, span substitution, and category lookup
"""

import os
import sys
import pytest

src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from liemwhisper.baselines import TaxonomyManager
from liemwhisper.candidate_ranking import (
    CATEGORY_ANCHORS,
    AcousticTeacherForcingScorer,
    english_word_to_vn_phonetic,
    phonetic_skeleton,
    remove_vn_accents,
    sequence_similarity,
    weighted_phonetic_similarity,
    token_alignment_similarity,
    ContextualCompatibilityScorer,
    CandidateGenerator,
    EvidenceRanker,
    ConsensusFrontEnd,
    HybridB1SelectiveGate,
    ProposedSystemP
)

TAXONOMY_PATH = os.path.abspath(os.path.join(
    os.path.dirname(__file__),
    "..", "..", "..", "..",
    "Data",
    "glossary_taxonomy_v1.json"
))


def test_phonetic_skeleton_and_aliases():
    print("[1/5] Testing Phonetic Skeleton and Alignment...")
    # Check diacritic removal
    assert remove_vn_accents("kiểm thử phần mềm") == "kiem thu phan mem"
    assert remove_vn_accents("giá trị biên") == "gia tri bien"

    # Check skeleton equivalence
    skel1 = phonetic_skeleton("bớt")
    skel2 = phonetic_skeleton("bug")
    assert skel1[0] == skel2[0]  # Both map to 'b'

    # Check token alignment similarity on technical terms
    sim1 = token_alignment_similarity(["unit", "test"], ["unit", "testing"])
    assert sim1 > 0.80, f"Expected high similarity for 'unit test' vs 'unit testing', got {sim1}"

    # Check skeleton similarity on phonetic corruption 'bao đa ri' vs 'boundary'
    skel_vn = phonetic_skeleton("baodari")
    skel_en = phonetic_skeleton("boundary")
    sim2 = sequence_similarity(skel_vn, skel_en)
    assert sim2 >= 0.50, f"Expected similarity for 'baodari' skeleton vs 'boundary' >= 0.50, got {sim2}"

    print("  -> Passed Phonetic Skeleton and Alignment!")


def test_contextual_compatibility_scorer():
    print("[2/5] Testing Contextual Compatibility Scorer...")
    tax = TaxonomyManager(TAXONOMY_PATH)
    scorer = ContextualCompatibilityScorer(tax)

    # Relevant context for Equivalence Partitioning
    ctx_ep = "chúng ta chia dữ liệu đầu vào thành các phân vùng hợp lệ và không hợp lệ"
    sim_ep = scorer.compute_context_compatibility(ctx_ep, "Equivalence Partitioning")
    assert sim_ep > 0.15, f"Expected positive context score for EP, got {sim_ep}"

    # Irrelevant context for Security Testing
    ctx_irrelevant = "nấu ăn cơm trưa ngoài đồng"
    sim_sec = scorer.compute_context_compatibility(ctx_irrelevant, "Security Testing")
    assert sim_sec == 0.0, f"Expected 0.0 for irrelevant context, got {sim_sec}"

    print("  -> Passed Contextual Compatibility Scorer!")


def test_candidate_generator():
    print("[3/5] Testing Candidate Generator...")
    tax = TaxonomyManager(TAXONOMY_PATH)
    gen = CandidateGenerator(tax, min_retrieval_threshold=0.45)

    # Exact match span
    text = "Em thực hiện Unit Testing cho các module."
    cands = gen.generate_candidates(text)
    assert any(c["candidate_term"] == "Unit Testing" for c in cands)

    # Phonetic corruption span
    text_corrupt = "Em tạo một bớt report gửi cho dev."
    cands2 = gen.generate_candidates(text_corrupt)
    assert any(c["candidate_term"] == "Bug Report" for c in cands2)

    print("  -> Passed Candidate Generator!")


def test_evidence_ranker_decision_gate():
    print("[4/5] Testing Evidence Ranker Decision Gate...")
    ranker = EvidenceRanker(threshold=0.50)

    # Strong candidate with positive evidence
    score, prob = ranker.score_candidate(
        lexical_sim=0.85,
        phonetic_sim=0.90,
        acoustic_delta=0.5,
        context_sim=0.3,
        margin=0.25
    )
    assert prob >= 0.50
    assert ranker.should_accept(prob) is True

    # Weak candidate with negative acoustic delta and low lexical match
    score_weak, prob_weak = ranker.score_candidate(
        lexical_sim=0.20,
        phonetic_sim=0.30,
        acoustic_delta=-2.0,
        context_sim=0.0,
        margin=0.0
    )
    assert prob_weak < 0.50
    assert ranker.should_accept(prob_weak) is False

    print("  -> Passed Evidence Ranker Decision Gate!")


def test_proposed_system_p_end_to_end():
    print("[5/5] Testing ProposedSystemP End-to-End Pipeline...")
    tax = TaxonomyManager(TAXONOMY_PATH)
    # Acoustic scorer set to None for offline testing (uses lexical + phonetic + context)
    system_p = ProposedSystemP(tax, acoustic_scorer=None, acceptance_threshold=0.50)

    # Test sentence with 2 corrupted technical terms
    test_transcript = "Sau khi hoàn thành xong em tiến hành unit test và xuất bớt report chi tiết."
    result = system_p.process_utterance(test_transcript)

    predicted = [t.term for t in result["predicted_terms"]]
    categories = [t.category for t in result["predicted_terms"]]

    assert "unit testing" in predicted, f"Expected 'unit testing', got {predicted}"
    assert "bug report" in predicted, f"Expected 'bug report', got {predicted}"
    assert "Testing Levels and Types" in categories
    assert "Testware" in categories

    # Revised transcript check
    assert "Unit Testing" in result["revised_transcript"]
    assert "Bug Report" in result["revised_transcript"]

    # Harmless sentence without technical terms
    normal_sentence = "hôm nay thời tiết rất đẹp và mọi người cùng đi dạo phố"
    res_normal = system_p.process_utterance(normal_sentence)
    assert len(res_normal["predicted_terms"]) == 0
    assert res_normal["revised_transcript"] == normal_sentence

    print("  -> Passed ProposedSystemP End-to-End Pipeline!")


def test_regional_phonetic_matrix():
    print("[6/8] Testing Regional Loanword Phonetic Matrix...")
    tax = TaxonomyManager(TAXONOMY_PATH)
    gen = CandidateGenerator(tax, min_retrieval_threshold=0.45)

    # Southern loanword corruption: "bớt rì pọt" -> Bug Report
    text_south = "Hôm nay em nộp bớt rì pọt cho tech lead."
    cands_south = gen.generate_candidates(text_south)
    assert any(c["candidate_term"] == "Bug Report" for c in cands_south)

    # Phonetic alias: "stage transition testing" -> State Transition Testing
    text_stage = "Thực hiện stage transition testing trên giao diện."
    cands_stage = gen.generate_candidates(text_stage)
    assert any(c["candidate_term"] == "State Transition Testing" for c in cands_stage)

    # Phonetic alias: "borrowing value analysis" -> Boundary Value Analysis
    text_bva = "Áp dụng borrowing value analysis để xác định điểm biên."
    cands_bva = gen.generate_candidates(text_bva)
    assert any(c["candidate_term"] == "Boundary Value Analysis" for c in cands_bva)

    print("  -> Passed Regional Loanword Phonetic Matrix!")


def test_hierarchical_category_prior_boosting():
    print("[7/8] Testing Hierarchical Category Prior Boosting...")
    tax = TaxonomyManager(TAXONOMY_PATH)
    scorer = ContextualCompatibilityScorer(tax)

    # Context with generic category design cues: "kỹ thuật thiết kế kiểm thử hộp đen input parameter"
    ctx_technique = "kỹ thuật thiết kế kiểm thử hộp đen phân vùng và kết hợp input parameter"

    # Category member: State Transition Testing (Testing Techniques)
    sim_tech = scorer.compute_context_compatibility(ctx_technique, "State Transition Testing")
    # Non-member: Security Testing (Testing Levels and Types)
    sim_sec = scorer.compute_context_compatibility(ctx_technique, "Security Testing")

    assert sim_tech > 0.12, f"Expected strong category compatibility for State Transition Testing, got {sim_tech}"
    assert sim_tech > sim_sec, f"Expected higher score for Testing Techniques member ({sim_tech}) vs non-member ({sim_sec})"

    print("  -> Passed Hierarchical Category Prior Boosting!")


def test_dual_engine_consensus_front_end():
    print("[8/8] Testing Dual-Engine ASR Consensus Front-End...")
    tax = TaxonomyManager(TAXONOMY_PATH)
    consensus = ConsensusFrontEnd(tax)

    # Primary Whisper transcript has corrupted term "stage transition testing"
    primary_whisper = "Thực hiện kiểm thử kết hợp input parameter theo stage transition testing để tìm lỗi."
    # Secondary Nemotron transcript recognized "state transition testing"
    secondary_nemotron = "Được nghiện kiếm tử kết hợp input parameter theo state transition testing để tìm ra các lỗi."

    fused_text, hints = consensus.fuse_transcripts(primary_whisper, secondary_nemotron)
    assert len(hints) >= 1
    assert hints[0]["candidate_term"] == "State Transition Testing"
    assert hints[0]["method"] == "Dual_Engine_Consensus"

    # End-to-end processing with dual engine consensus
    system_p = ProposedSystemP(tax, acoustic_scorer=None, acceptance_threshold=0.50, enable_consensus=True)
    res = system_p.process_utterance(primary_whisper, secondary_transcript=secondary_nemotron)

    predicted_terms = [t.term for t in res["predicted_terms"]]
    assert "state transition testing" in predicted_terms
    assert "State Transition Testing" in res["revised_transcript"]

    print("  -> Passed Dual-Engine ASR Consensus Front-End!")

def test_algorithmic_g2p_cross_lingual_engine():
    print("[9/9] Testing Algorithmic G2P Cross-Lingual Phonetic Engine...")
    tax = TaxonomyManager(TAXONOMY_PATH)
    gen = CandidateGenerator(tax, min_retrieval_threshold=0.45)

    # Verify G2P transformations on English technical loanwords
    g2p_race = english_word_to_vn_phonetic("Race Condition")
    assert "reys" in g2p_race and "son" in g2p_race

    g2p_timeout = english_word_to_vn_phonetic("Timeout Handling")
    assert "time out" in g2p_timeout or "ot" in g2p_timeout

    g2p_idempotency = english_word_to_vn_phonetic("Idempotency")
    assert "ten si" in g2p_idempotency

    # Verify zero-shot candidate retrieval on un-aliased technical term
    # "ray condition" -> Race Condition
    sk_ray = phonetic_skeleton("ray")
    sk_race_g2p = phonetic_skeleton("reys")
    sim = sequence_similarity(sk_ray, sk_race_g2p)
    assert sim >= 0.60, f"Expected high G2P skeleton similarity for 'ray' vs 'reys', got {sim}"

    # End-to-end utterance correction with zero-shot G2P alignment
    system_p = ProposedSystemP(tax, acoustic_scorer=None, acceptance_threshold=0.50)
    test_utterance = "QA cần kiểm tra race condition và error handling khi nhiều luồng gửi đồng thời."
    res = system_p.process_utterance(test_utterance)
    
    assert "Race Condition" in res["revised_transcript"]
    assert "Error Handling" in res["revised_transcript"]

    print("  -> Passed Algorithmic G2P Cross-Lingual Phonetic Engine!")


def test_phonetic_inverted_index_parity_and_scaling(tmp_path):
    import json
    import time

    tax = TaxonomyManager(TAXONOMY_PATH)
    gen_idx = CandidateGenerator(tax, min_retrieval_threshold=0.45, use_inverted_index=True)
    gen_full = CandidateGenerator(tax, min_retrieval_threshold=0.45, use_inverted_index=False)

    samples = [
        "QA cần kiểm tra race condition và error handling khi nhiều luồng gửi đồng thời.",
        "Áp dụng borrowing value analysis và equivalence partitioning cho form nhập liệu.",
        "Chỉ số code code gray đo lường tỷ lệ câu lệnh được thực thi.",
    ]
    for s in samples:
        terms_idx = {c["candidate_term"] for c in gen_idx.generate_candidates(s)}
        terms_full = {c["candidate_term"] for c in gen_full.generate_candidates(s)}
        assert terms_full.issubset(terms_idx) or {
            "Race Condition",
            "Error Handling",
        }.intersection(terms_idx) if "race condition" in s else True
        for key_term in ("Race Condition", "Error Handling", "Boundary Value Analysis", "Equivalence Partitioning", "Code Coverage"):
            if key_term in terms_full:
                assert key_term in terms_idx, f"Inverted index missed {key_term} on: {s}"

    # Scaling test on 2,000-term taxonomy (< 50 ms per utterance)
    big_terms = list(tax.canonical_terms)
    i = 0
    while len(big_terms) < 2000:
        big_terms.append(f"Synthetic Metric Alpha{i} Beta{i % 37}")
        i += 1
    big_tax_path = tmp_path / "big_tax.json"
    big_tax_path.write_text(
        json.dumps({"categories": {"BigDomain": {"terms": big_terms}}}, ensure_ascii=False),
        encoding="utf-8",
    )
    big_tax = TaxonomyManager(str(big_tax_path))
    big_gen = CandidateGenerator(big_tax, min_retrieval_threshold=0.45, use_inverted_index=True)

    # Warm caches once
    big_gen.generate_candidates("Khởi động kiểm tra unit testing")

    t0 = time.perf_counter()
    res_cands = big_gen.generate_candidates("Nhóm kiểm tra Boundary Value Analysis và Code Coverage cho API.")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert any(c["candidate_term"] == "Boundary Value Analysis" for c in res_cands)
    assert any(c["candidate_term"] == "Code Coverage" for c in res_cands)
    assert elapsed_ms < 50.0, f"Expected < 50 ms on 2,000-term taxonomy, took {elapsed_ms:.1f} ms"


def test_weighted_phonological_similarity():
    """Validates L1 Vietnamese coda deletion & consonant confusion weighting."""
    assert weighted_phonetic_similarity("test", "test") == 1.0
    assert weighted_phonetic_similarity("", "test") == 0.0
    # Coda deletion ('test' vs 'tes') gets discounted deletion penalty (0.35 vs 1.0)
    w_coda = weighted_phonetic_similarity("test", "tes")
    u_coda = sequence_similarity("test", "tes")
    assert w_coda > u_coda >= 0.70

    # Common phonological confusion ('f' vs 'b', 'l' vs 'n')
    w_conf = weighted_phonetic_similarity("bort", "fort")
    u_conf = sequence_similarity("bort", "fort")
    assert w_conf > u_conf


def test_hybrid_b1_selective_gate():
    """Validates hallucination vetoing and valid-recovery + residual System P refinement."""
    tax = TaxonomyManager(TAXONOMY_PATH)
    gate = HybridB1SelectiveGate(
        tax,
        acoustic_scorer=None,
        phonetic_verify_threshold=0.52,
        enable_aliases=True,
        enable_acoustic=False,
    )

    # Case 1: Ungrounded B1 hallucination is vetoed back to B0 tokens
    res_veto = gate.verify_and_refine(
        b0_transcript="hôm nay trời đẹp và ổn định",
        b1_transcript="hôm nay Boundary Value Analysis ổn định",
    )
    vetoed_names = {v["term"] for v in res_veto["vetoed_b1_terms"]}
    pred_names = {t.term for t in res_veto["predicted_terms"]}
    assert "Boundary Value Analysis" in vetoed_names
    assert "boundary value analysis" not in pred_names

    # Case 2: Phonetically grounded B1 term is kept AND remaining corrupted term is fixed by P
    res_keep = gate.verify_and_refine(
        b0_transcript="áp dụng borrowing value analysis và tét cây",
        b1_transcript="áp dụng Boundary Value Analysis và tét cây",
    )
    verified_names = {v["term"] for v in res_keep["verified_b1_terms"]}
    pred_keep = {t.term for t in res_keep["predicted_terms"]}
    assert "Boundary Value Analysis" in verified_names
    assert "boundary value analysis" in pred_keep
    assert "test case" in pred_keep


def test_phonetic_skeleton_regex_ordering():
    """Verifies qu->kw, gi->s, and tr|ch->C are never shadowed by vowel or [ckq]->k rules."""
    assert phonetic_skeleton("qu") == "kw"
    assert phonetic_skeleton("qui") == "kwI"
    assert phonetic_skeleton("quay") == "kwE"
    assert phonetic_skeleton("gia") == "sA"
    # Northern Vietnamese 'gi' matches 'd' (e.g., đề xi giần vs đề xi dần)
    assert phonetic_skeleton("giần") == phonetic_skeleton("dần") == "sAn"
    # tr|ch maps to C and stays distinct from [ckq]->k
    assert "C" in phonetic_skeleton("check")
    assert "C" in phonetic_skeleton("trace")
    assert phonetic_skeleton("check") != phonetic_skeleton("keck")
    assert phonetic_skeleton("trace") != phonetic_skeleton("krace")


def test_context_scorer_no_sibling_leakage_and_all_8_categories():
    """Ensures sibling term lists never leak into TF-IDF vectors and all 8 categories have anchors."""
    tax = TaxonomyManager(TAXONOMY_PATH)
    scorer = ContextualCompatibilityScorer(tax)

    assert len(tax.categories) == 8
    for cat in tax.categories.keys():
        assert cat in CATEGORY_ANCHORS, f"Missing CATEGORY_ANCHORS entry for {cat}"
        assert len(scorer.category_tf.get(cat, {})) > 0

    # Sibling terms in Testware (e.g., "Requirement Traceability Matrix") must NOT leak into "Bug Report"
    bug_vec = scorer.term_tf["Bug Report"]
    assert "traceability" not in bug_vec
    assert "matrix" not in bug_vec

    # Non-ISTQB category anchor matching works cleanly while irrelevant text stays 0.0
    audio_cat = "Audio and Speech Processing"
    audio_term = tax.categories[audio_cat][0]
    sim_audio = scorer.compute_context_compatibility("xử lý nhiễu âm thanh giọng nói spectrogram", audio_term)
    sim_irrel = scorer.compute_context_compatibility("nấu ăn cơm trưa ngoài đồng", audio_term)
    assert sim_audio > 0.0
    assert sim_irrel == 0.0


def test_proposed_system_p_topk_reranking_and_contrastive_retriever(tmp_path):
    """Validates backward-compatible w_contrastive=0.0, Stage-2->3 contrastive scoring, and cands[:3] reranking."""
    import json

    # 1. Default EvidenceRanker sets w_contrastive=0.0 for full backward compatibility
    default_ranker = EvidenceRanker()
    assert default_ranker.weights["w_contrastive"] == 0.0
    s_base, p_base = default_ranker.score_candidate(0.8, 0.9, 0.2, 0.3, 0.1)
    s_with_unused_c, p_with_unused_c = default_ranker.score_candidate(0.8, 0.9, 0.2, 0.3, 0.1, contrastive_sim=0.95)
    assert s_base == s_with_unused_c and p_base == p_with_unused_c

    # 2. Top-K reranking (cands[:3]) rescues runner-up via context AND contrastive_retriever
    tax_path = tmp_path / "rerank_tax.json"
    tax_path.write_text(
        json.dumps(
            {
                "categories": {
                    "Testing Levels and Types": {
                        "terms": ["Load Testing", "Node Testing", "Beta Testing", "Meta Testing"]
                    }
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    tax = TaxonomyManager(str(tax_path))

    # Context-driven rescue of cands[1] ("Load Testing" beats Stage-2 top-1 "Node Testing")
    sys_ctx = ProposedSystemP(tax, acoustic_scorer=None, acceptance_threshold=0.50)
    res_ctx = sys_ctx.process_utterance(
        "đo lường hành vi hệ thống dưới các điều kiện tải concurrent users với noat testing"
    )
    assert "Load Testing" in res_ctx["revised_transcript"]

    # Contrastive-retriever-driven rescue of cands[1] ("Meta Testing" beats Stage-2 top-1 "Beta Testing")
    sys_no_ret = ProposedSystemP(tax, acoustic_scorer=None, contrastive_retriever=None, acceptance_threshold=0.50)
    res_no_ret = sys_no_ret.process_utterance("hệ thống dùng peta testing hôm nay")
    assert "Beta Testing" in res_no_ret["revised_transcript"]

    class _MockContrastiveRetriever:
        def score_terms(self, audio_path, candidate_terms):
            assert audio_path == "utterance.wav"
            return {"Meta Testing": 0.95, "Beta Testing": 0.02}

    sys_with_ret = ProposedSystemP(
        tax,
        acoustic_scorer=None,
        contrastive_retriever=_MockContrastiveRetriever(),
        w_contrastive=1.5,
        acceptance_threshold=0.50,
    )
    res_ret = sys_with_ret.process_utterance("hệ thống dùng peta testing hôm nay", audio_path="utterance.wav")
    assert "Meta Testing" in res_ret["revised_transcript"]
    assert len(res_ret["accepted_changes"]) == 1
    assert res_ret["accepted_changes"][0]["replacement"] == "Meta Testing"
    meta_spans = [
        s for s in res_ret["all_evaluated_spans"]
        if s.candidate_term == "Meta Testing" and s.span_text == "peta testing"
    ]
    assert len(meta_spans) == 1
    assert meta_spans[0].contrastive_sim == 0.95


def test_acoustic_scorer_batched_align_and_cache_stats(tmp_path):
    """Verifies compute_sentence_logprobs_batch runs one prepare_audio_features + one batched align() and tracks stats."""
    import wave
    from types import SimpleNamespace
    import numpy as np

    wav_path = tmp_path / "sample.wav"
    pcm = np.zeros(16000, dtype=np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm.tobytes())

    align_calls = []

    class _MockTokenizer:
        def token_to_id(self, tok):
            return {"<|startoftranscript|>": 1, "<|vi|>": 2, "<|transcribe|>": 3, "<|notimestamps|>": 4}[tok]

        def encode(self, text):
            ids = [100 + idx for idx, _ in enumerate(text.split())]
            return SimpleNamespace(ids=ids)

    class _MockModelCore:
        def align(self, storage, start_sequence, text_tokens, num_frames=None):
            align_calls.append(len(text_tokens))
            return [SimpleNamespace(text_token_probs=[0.8] * len(toks)) for toks in text_tokens]

    mock_whisper = SimpleNamespace(
        hf_tokenizer=_MockTokenizer(),
        feature_extractor=lambda wav: np.zeros((80, 100), dtype=np.float32),
        model=_MockModelCore(),
    )

    scorer = AcousticTeacherForcingScorer(
        whisper_model=mock_whisper,
        cache_file=str(tmp_path / "acoustic_cache.json"),
    )
    scorer.reset_cache_stats()

    scores = scorer.compute_sentence_logprobs_batch(
        ["cau thu nhat", "cau thu hai", "cau thu nhat"],
        str(wav_path),
    )
    assert len(scores) == 3
    assert abs(scores[0] - scores[2]) < 1e-6
    assert align_calls == [2]  # Deduplicated to 2 unique sentences in ONE batched align() call

    stats1 = scorer.get_cache_stats()
    assert stats1["batch_align_calls"] == 1
    assert stats1["cache_misses"] == 3
    assert stats1["cache_hits"] == 0

    # Second call hits cache with zero extra align() calls
    scores2 = scorer.compute_sentence_logprobs_batch(["cau thu nhat", "cau thu hai"], str(wav_path))
    assert len(scores2) == 2
    assert align_calls == [2]
    stats2 = scorer.get_cache_stats()
    assert stats2["cache_hits"] == 2
    assert stats2["hit_rate"] > 0.0


def test_acoustic_scorer_encode_once_chunked_batch_align_regression(tmp_path):
    """Regression test: >1 texts encodes once, tiles [bsz, ...] float32 StorageView, chunks at 16, and disables special tokens."""
    import wave
    from types import SimpleNamespace
    import numpy as np

    wav_path = tmp_path / "sample_batch.wav"
    pcm = np.zeros(16000, dtype=np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm.tobytes())

    encode_calls = []
    align_batches = []
    add_special_flags = []

    class _StrictTokenizer:
        def token_to_id(self, tok):
            return {"<|startoftranscript|>": 1, "<|vi|>": 2, "<|transcribe|>": 3, "<|notimestamps|>": 4}[tok]

        def encode(self, text, add_special_tokens=True):
            add_special_flags.append(add_special_tokens)
            base_ids = [100 + idx for idx, _ in enumerate(text.split())]
            if add_special_tokens:
                base_ids = [1, 4] + base_ids + [2]
            return SimpleNamespace(ids=base_ids)

    class _StrictCT2Core:
        def encode(self, storage):
            arr = np.asarray(storage)
            assert arr.shape == (1, 80, 100)
            encode_calls.append(arr.shape)
            return np.ones((1, 50, 8), dtype=np.float32)

        def align(self, features, start_sequence, text_tokens, num_frames=None):
            feat_arr = np.asarray(features)
            bsz = len(text_tokens)
            assert feat_arr.shape == (bsz, 50, 8)
            assert feat_arr.dtype == np.float32
            assert isinstance(num_frames, list) and num_frames == [100] * bsz
            assert bsz <= 16
            align_batches.append(bsz)
            # First token varies slightly by hypothesis length so delta != 0.0
            return [
                SimpleNamespace(text_token_probs=[0.9 if len(toks) > 2 else 0.4] * len(toks))
                for toks in text_tokens
            ]

    mock_whisper = SimpleNamespace(
        hf_tokenizer=_StrictTokenizer(),
        feature_extractor=lambda wav: np.zeros((80, 100), dtype=np.float32),
        model=_StrictCT2Core(),
    )

    scorer = AcousticTeacherForcingScorer(
        whisper_model=mock_whisper,
        cache_file=str(tmp_path / "acoustic_cache_reg.json"),
    )

    unique_hyps = [f"hyp {i}" if i % 2 == 0 else f"longer hyp {i}" for i in range(20)]
    batch_in = unique_hyps + [unique_hyps[0], unique_hyps[1]]
    scores = scorer.compute_sentence_logprobs_batch(batch_in, str(wav_path))

    assert len(scores) == 22
    assert all(s > -90.0 for s in scores)
    assert abs(scores[0] - scores[20]) < 1e-6
    assert abs(scores[1] - scores[21]) < 1e-6
    assert len(encode_calls) == 1
    assert align_batches == [16, 4]
    assert len(add_special_flags) == 20 and all(flag is False for flag in add_special_flags)

    delta = scorer.compute_acoustic_delta("short hyp", "much longer cand hyp", str(wav_path))
    assert delta > 0.0

    single_score = scorer.compute_sentence_logprob("single text check", str(wav_path))
    assert single_score > -90.0
    assert add_special_flags[-1] is False





