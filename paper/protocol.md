# LiemWhisper Research Protocol (Q3 Journal Standard)

> **Status:** Updated Q3-aligned research protocol governing split construction, dataset cleaning, unified evaluation metrics, statistical inference, and ethics controls. Every empirical claim in the manuscript must be directly traceable to frozen artifacts produced under this protocol.

---

## 1. Task Definition & Research Questions

Given a Vietnamese–English code-switched utterance $x(t)$ (isolated exam answer, continuous sentence, or VAD-segmented lecture chunk) and a versioned domain glossary $\mathcal{V}$ (253 canonical terms across 8 IT categories in `glossary_taxonomy_v1.json`), LiemWhisper addresses:

1. **Zero-Shot Spoken Term Retrieval (Stage 2):** Rank canonical glossary terms $c_k \in \mathcal{V}$ from utterance or frame-level acoustic representations aligned with text representations.
2. **Non-Destructive Terminology Grounding & Selective Correction (Stage 3):** Detect corrupted loanword spans in a frozen ASR transcript $y_{\text{raw}}$, verify candidates using cross-lingual Vietnamese–English G2P similarity, contextual compatibility, contrastive retrieval prior, and teacher-forced acoustic log-likelihood ratios ($\Delta_{\text{acoustic}}$), and emit calibrated in-place replacements only when acceptance confidence exceeds $\theta_{\text{gate}}$; otherwise preserve $y_{\text{raw}}$ verbatim (*safe retention*).

### Research Questions
- **RQ1 (Contrastive Retrieval & Cross-Attention):** Can lightweight projection/cross-attention heads trained with corrected live `logit_scale` multiplication and prototype cross-entropy retrieve strictly unseen technical terms when speakers and terms are jointly disjoint?
- **RQ2 (Algorithmic G2P & Unified Multi-Evidence Gating):** How effectively do cross-lingual G2P skeletons, weighted phonetic edit distance, Stage 2 retrieval priors, and teacher-forced acoustic verification reduce harmful corrections (HCR) compared to glossary prompting (`B1`), fuzzy matching (`B2`), and neural/LLM post-ASR error correction?
- **RQ3 (Generalization, Negative Controls & Long-Form Processing):** How well does the framework generalize to out-of-domain terms without test-derived aliases (`Zero-Alias`), suppress false insertions on term-free Vietnamese speech (`No-Term Control`), and scale to multi-minute lectures via chunked acoustic verification?
- **RQ4 (Downstream ASR & Safety Trade-Off):** Does integrating selective gating with multilingual (`Whisper-small`) and Vietnamese-adapted (`PhoWhisper-small`) backbones improve technical term F1 without degrading fluent native Vietnamese prose?

---

## 2. Split Hygiene & Leakage-Control Rules

All Q3 experiments enforce **four non-negotiable leakage guards**:

1. **Speaker-Disjoint End-to-End Splits ($S_{\text{train}} \cap S_{\text{test}} = \emptyset$):**
   - In `gold_with_asr_v2_clean.csv`, all 136 speakers (`SPK_001..SPK_136`) are strictly partitioned into `train` (98 speakers, 1,543 total / 1,429 `clean_gold`), `val` (20 speakers, 308 total / 304 `clean_gold`), and `test` (18 speakers, 245 total / 235 `clean_gold`) with **zero speaker overlap** across any pair of splits.
2. **Joint Speaker- and Term-Disjoint Unseen Retrieval ($S_{\text{train}} \cap S_{\text{test}} = \emptyset \land T_{\text{train}} \cap T_{\text{test}} = \emptyset$):**
   - Unlike the legacy 508 benchmark (which pooled speakers across Q01–Q15 and exhibited 134/135 speaker overlap between test and complement splits plus $74.36\%$ prompt–term NMI), Q3 zero-shot retrieval splits MUST be constructed strictly from `clean_gold` rows such that **both** speakers and target terms are completely disjoint between training and evaluation.
   - Any remaining structural correlation (e.g., prompt-question NMI) must be measured and reported alongside a text-only prompt prior baseline.
3. **Validation-Only Calibration & Cache Coverage Parity:**
   - All `EvidenceRanker` weights ($w_{\text{lex}}, w_{\text{phon}}, w_{\text{acoust}}, w_{\text{ctx}}, w_{\text{margin}}, w_{\text{contrastive}}, b$) and gate thresholds ($\theta_{\text{gate}}, \theta_{\text{single}}$) are fitted and swept **exclusively on `val`**, never on `test`.
   - Teacher-forced acoustic scoring (`AcousticTeacherForcingScorer`) must achieve audited live/cached pair coverage across both `val` and `test` (explicitly reporting cache hit percentages; zero uncalibrated fallback constants).
4. **Zero-Alias vs. Curated-Lexicon Separation:**
   - Zero-shot generalization experiments must evaluate with `DOMAIN_PHONETIC_ALIASES = {}` (`enable_aliases=False`). Any curated alias dictionary must be strictly held out from test utterances or explicitly labeled as an upper-bound in-domain deployment configuration.

---

## 3. Dataset Cleaning & Quality Audit Policy

Raw annotations (`Data/gold_with_asr_v1.csv`, immutable `SHA-256: 5e7a2777...`) are audited by `research/scripts/clean_dataset_for_q3.py` to generate `Data/gold_with_asr_v2_clean.csv` and `Data/dataset_cleaning_audit.json`:

1. **PII Removal:** Strip `speaker_name` and deterministically pseudonymize `speaker_id` to `SPK_001..SPK_136`.
2. **Row Audit Classification (`audit_status`):**
   - `clean_gold` ($n = 1,968$: 1,429 train / 304 val / 235 test): verified non-empty `gold_terms`, reviewed transcript (`review_status != double_annotation_pending_review`), non-corrupted metadata.
   - `corrupted_empty_label_excluded` ($n = 88$: 81 train / 1 val / 6 test): rows with empty `gold_terms` caused by truncated audio (`REC_0247`), unedited raw ASR copied as verbatim (`REC_0907, REC_0910, REC_0915, REC_0916`), or cross-prompt mismatch (`REC_2032`). Excluded from primary `clean_gold` evaluation; full $N=245$ test metrics are reported alongside `N=235` `clean_gold` for transparency.
   - `pending_review_flagged` ($n = 40$: 33 train / 3 val / 4 test): `double_annotation_pending_review` rows flagged until adjudicated.
3. **Inter-Annotator Agreement (IAA):** Report double-annotation agreement on the audited $n=300$ subset (`mean_word_agreement = 89.34%`, `mean_char_agreement = 91.86%`, `mean_term_jaccard = 87.78%`, taxonomy Cohen's $\kappa = 0.8713$, binary term-presence $\kappa = 0.1321$ with prevalence explanation).
4. **No-Term Negative Control (`Data/benchmark_100_noterm_vn.csv`):** 100 clean Vietnamese utterances (`expected_terms = ""`) verified to contain 0 canonical glossary terms via `ExactMatchingBaseline`, used to measure False Insertion Rate (FIR).

---

## 4. Unified Metric Definitions

All benchmarks evaluate against human-verified `verbatim_transcript` (never raw `prompt_text`):

- **ASR Accuracy:** Uncapped Corpus Word Error Rate ($\text{WER}$) and Character Error Rate ($\text{CER}$), plus Relative Error Reduction ($\text{RER} = (\text{WER}_{\text{base}} - \text{WER}_{\text{post}}) / \text{WER}_{\text{base}}$).
- **Retrieval & Grounding:** Macro/Micro Recall@$K$, Mean Reciprocal Rank ($\text{MRR}$), occurrence-level Term Precision/Recall/F1, End-to-End Term-Category F1, and **unbiased Category Macro-F1** (counting all gold-category FN and predicted-category FP in `per_category_stats` across all 8 taxonomy categories).
- **Unified Safety & Correction Definitions (Disambiguating Legacy Tables):**
  1. **Utterance-Conditioned Harmful Correction Rate ($\text{HCR}_{\text{utt}}$):**
     $$\text{HCR}_{\text{utt}} = \frac{\text{Originally correct utterances degraded by post-processing}}{\text{Originally correct baseline utterances } (\texttt{term\_fn} = 0 \land \texttt{term\_fp} = 0)}$$
     *(Primary safety metric in `SafetyMetricsEvaluator` on multi-utterance test splits.)*
  2. **Corpus-Wide Harmful Correction Rate ($\text{HCR}_{\text{all}}$):**
     $$\text{HCR}_{\text{all}} = \frac{\text{Utterances degraded on originally valid spans}}{\text{Total evaluated utterances } N}$$
     *(Reported alongside $\text{HCR}_{\text{utt}}$ on single-target sentence benchmarks such as the 200-sentence pilot to ensure 1:1 comparability across tables.)*
  3. **Correction Success Rate ($\text{CSR}$):** Proportion of baseline-erroneous utterances (or erroneous target spans) fully repaired to match gold annotations with zero new false positives.
  4. **No-Term False Insertion Rate ($\text{FIR}$):** Proportion of term-free utterances (`gold_terms = []`) into which a system erroneously inserts one or more glossary terms.
- **Runtime Efficiency:** Real-Time Factor ($\text{RTF} = \text{Processing Time} / \text{Audio Duration}$) and mean latency ($\text{ms}$) measured over **all** test recordings ($N = 245$ / $N = 235$), never a small subset.

---

## 5. Statistical Testing Protocol

1. **Two-Sided Speaker-Clustered Paired Bootstrap:** Resample speaker clusters with replacement ($B = 2{,}000$ resamples, seed `42`, preserving intra-speaker correlation; Bisani & Ney, 2004; Liu & Peng, 2020) to estimate 95% percentile confidence intervals for $\Delta\text{WER}$ and $\Delta\text{F1}$.
2. **Exact Empirical Two-Sided $p$-Values:** Report two-sided bootstrap $p$-values bounded below by $\frac{1}{B + 1}$ (e.g., $p < 0.0005$ for $B = 2{,}000$, never reporting `p = 0.0`).
3. **Holm-Bonferroni Multiplicity Control:** Adjust raw two-sided $p$-values across all $m$ pairwise baseline comparisons using the Holm-Bonferroni step-down procedure (Holm, 1979) at family-wise $\alpha = 0.05$. Report both significant gains and non-significant/negative results transparently.

---

## 6. Controls & Mandatory Baselines

Every Q3 evaluation table must compare against matched, reproducible controls:
1. **B0 (Whisper-Small):** Frozen multilingual ASR + exact taxonomy matching.
2. **B0-Pho (PhoWhisper-Small):** Frozen Vietnamese-adapted ASR + exact taxonomy matching (plus `PhoWhisper-Small + System P`).
3. **B1 (Glossary Prompting):** Frozen Whisper-Small conditioned on domain glossary prompting.
4. **B2 (Lexical Fuzzy Matching):** Post-ASR string matching without cross-lingual G2P or acoustic verification.
5. **B3-T5 / LLM EC:** Neural post-ASR error correction (`NeuralErrorCorrector` T5-LoRA and/or LLM prompting baseline).
6. **Stage 2 Retrieval Variants:** Prompt-only prior vs. `E0-ProtoCE` vs. `E0-HardNeg` vs. `CrossAttentionContrastiveModel`.
7. **Unified Stage 2+3 & Calibrated Ablations:** `P (Zero-Alias, Val-Calibrated)`, `P (Full Unified Stage 2->3, Val-Calibrated)`, `Hybrid B1 + Selective Gate`, and `w/o Acoustic`, `w/o Context`, `w/o Gate` ablations.
