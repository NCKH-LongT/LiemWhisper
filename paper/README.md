# LiemWhisper Paper Workspace

**Working Title:** *LiemWhisper: Phonetic-Aware Cross-Modal Contrastive Learning and Multi-Evidence Selective Gating for Vietnamese–English Spoken Technical Terminology*

## Workspace Artifacts
- [protocol.md](protocol.md): Q3-aligned research protocol covering split hygiene ($S_{\text{train}} \cap S_{\text{test}} = \emptyset$, $T_{\text{train}} \cap T_{\text{test}} = \emptyset$), `gold_with_asr_v2_clean.csv` cleaning policy, unified HCR/CSR/FIR definitions, and two-sided Holm-Bonferroni statistical testing.
- [ethics_and_datasheet.md](ethics_and_datasheet.md): Human-subjects ethics SOP, honest institutional IRB status (FPTU IRB protocol ID pending departmental sign-off), `tool/backend` consent/withdrawal/pseudonymization controls, and Datasheets for Datasets / NLP Data Statement.
- [Bib_references.bib](Bib_references.bib): Verified BibTeX bibliography linted with `bib_lint.py` and validated against Crossref/OpenAlex/arXiv via `verify_citations.py`.
- [literature-matrix.md](literature-matrix.md): Comparative related-work matrix aligned 1:1 with `Bib_references.bib` (verified author attributions, venues, and relevance to LiemWhisper).
- [reproducibility_manifest.json](reproducibility_manifest.json): Cryptographic SHA-256 inventory and model/environment specification (to be refreshed after final Q3 benchmark freeze).
- Manuscripts & Figures: `LiemWhisper_ICIIT2027_ACM.tex`, `LiemWhisper_FU_HCM_SRC_IEEE.tex`, `manuscript_v1.md`, and `Figures/`.

## Q3 Scientific Integrity Rules
1. **Leakage-Free Splits:** End-to-end evaluation must enforce $S_{\text{train}} \cap S_{\text{test}} = \emptyset$; zero-shot unseen-term retrieval must enforce **both** $S_{\text{train}} \cap S_{\text{test}} = \emptyset$ and $T_{\text{train}} \cap T_{\text{test}} = \emptyset$, with validation-only `EvidenceRanker` calibration (`val` split only).
2. **Dataset Hygiene:** Evaluate against `Data/gold_with_asr_v2_clean.csv` (`clean_gold`: 1,968 rows across 136 pseudonymized speakers `SPK_001..SPK_136`, excluding the 88 `corrupted_empty_label_excluded` rows and flagging the 40 `pending_review_flagged` rows), alongside `benchmark_100_noterm_vn.csv` for false-insertion measurement.
3. **Unified Metrics & Rigorous Inference:** Distinguish Utterance-Conditioned $\text{HCR}_{\text{utt}}$ from Corpus-Wide $\text{HCR}_{\text{all}}$, report unbiased Category Macro-F1 across all 8 taxonomy categories, measure latency/RTF across all $N=245$ (and $N=235$ clean) test utterances, and report two-sided speaker-clustered bootstrap intervals ($B=2{,}000$, $p \ge 1/(B+1)$) with Holm-Bonferroni multiplicity correction.
4. **Citation & Ethics Integrity:** Never fabricate citations, DOIs, experimental outputs, or IRB numbers; never commit raw participant audio, `speaker_name`, student IDs (`MSSV`), emails, or unredacted survey attributes to Git.
