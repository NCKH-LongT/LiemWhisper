# LiemWhisper — TODO / Research & Development Backlog

> Status: planned unless checked and supported by a merged implementation and a verification record. Priority: secure collection platform first, independent retrieval experiment second.

## Phase 0 — Governance and project setup
- [x] Define product/research scope and directory layout in README.
- [ ] Confirm university ethics/IRB-equivalent review before recruiting students. *(Protocol drafted in `paper/ethics_and_datasheet.md`; formal IRB Protocol ID pending institutional assignment.)*
- [x] Define consent and withdrawal procedure (no academic penalty for refusing). *(`paper/ethics_and_datasheet.md` + `tool/backend/app/main.py` server-enforced consent and cascade withdrawal deletion.)*
- [x] Define dataset license, speaker anonymity, retention, deletion and access roles. *(`Apache-2.0`, `CITATION.cff`, salted `SPK_` pseudonymization, PII scrubbing, RBAC export controls.)*
- [ ] Create local dev environment, formatting, lint, tests, container setup and Jenkins pipeline.
- [ ] Protect secrets and personally identifiable data; document backups.

## Phase 1 — Backend / Admin — MVP
- [x] FastAPI app, SQLite schema (WAL mode) / PostgreSQL ready, Swagger docs and healthcheck.
- [x] RBAC: Admin, Reviewer, Student; authentication, session tokens, audit fields.
- [x] Course CRUD; bulk import/upload approved text prompts with automatic term extraction.
- [x] Sentence/utterance prompts: language, expected text, target_terms, difficulty, category.
- [x] Generate prompt assignments per consenting participant with progress tracking.
- [x] Survey configuration; consent records with policy version and timestamp, withdrawal/deletion endpoint.
- [x] Idempotent recording upload, multi-format validation (WebM, MP4, WAV, OGG), upload size limits.
- [x] Range-request audio streaming API for direct in-browser playback for reviewer and participant.
- [x] Reviewer labeling API: audio playback, verbatim correction, status (approve/reject/rerecord), notes.
- [x] Admin dashboard: collection progress, coverage per prompt, review queue, approved minutes.
- [x] Export approved, consent-eligible manifest (JSON, CSV) and complete ZIP archive (audio + manifests).
- [x] Automated tests: multi-format upload, invalid audio, streaming, review flow, withdrawal and export.

## Phase 2 — Student web recording — MVP
- [x] Responsive Next.js pages: invitation/login, informed consent, survey, card-by-card studio queue.
- [x] Browser microphone permissions, record/stop, real-time waveform visualizer, playback, re-record and submit.
- [x] Present exact server-provided prompt text, highlighted technical terms, recording guidance.
- [x] Persist assignment state on server & localStorage, clear indicator of pending/confirmed uploads.
- [x] Handle mic denied, browser reload, auto-resume, multi-browser audio (Chrome/Edge WebM, Safari iOS MP4).
- [x] Accessibility and mobile-friendly responsive design, completion celebration screen.
- [x] Restrict collection to authorized participants and prevent prompt access leakage.

## Phase 3 — Data quality and annotation
- [x] Dataset manifest schema with speaker, audio, prompt, transcript, language labels, term spans.
- [x] Verify raw sample rate/codec/duration; derive 16-kHz mono WAV without overwriting originals.
- [x] Quality checks: clipping, silence, duplicates, truncated utterances, low-volume recordings. *(Programmatically audited in `Data/dataset_cleaning_audit.json`: `1,968 clean_gold`, `88 corrupted_empty_label_excluded`, `40 pending_review_flagged` remaining for human adjudication.)*
- [x] At least two independent annotators for a subset, adjudication protocol and agreement reporting. *(`Data/annotator_assignments/iaa_qc_report.json`: `n=300`, 85.33% consensus, `kappa_taxonomy=0.8713`, `kappa_term_presence=0.1321`.)*
- [x] Split by speaker and target term; create out-of-domain test when data supports it.
- [x] Human-verified transcript != expected prompt; flag incomplete or altered readings.
- [x] Publish only aggregate/anonymized statistics unless explicit rights allow release of samples.

## Phase 4 — Research baselines
- [x] Freeze model/checkpoint revisions and experimental configuration. *(`q3_e0_protoce.pt`, `q3_e0_hardneg.pt`, `q3_cross_attn.pt`, and SHA-256 checksums locked in `paper/reproducibility_manifest.json`.)*
- [x] Frozen PhoWhisper speech encoder + pooled projection.
- [x] Multilingual text encoder + projection; normalize to shared 256/512-dimensional space.
- [x] Baseline text G2P/IPA encoder and phoneme-only retrieval.
- [x] Symmetric InfoNCE with duplicate-positive handling.
- [x] FAISS vector search and Top-K retrieval on isolated spoken technical terms.
- [x] Baseline against lexical matching, untrained projections and existing speech–text retrieval approaches.
- [x] Evaluate Recall@1, Recall@5, MRR, hard-negative accuracy, calibration and latency.
- [x] Report confidence intervals clustered by speaker, with clean unseen-term test.

## Phase 5 — Proposed phonetic-aware method
- [ ] Phoneme supervision using independently validated pronunciation labels and variants.
- [x] Acoustic confusability-based hard negatives (e.g., test case / test data).
- [ ] Compare text-only, phoneme-only and fused text+phoneme encoders.
- [ ] Ablation phonetic loss, fusion weights, projection dimension and frozen vs LoRA encoder.
- [x] Include speech segments with **no glossary terms** and report false positive insertions. *(`Data/benchmark_100_noterm_vn.csv` and `Data/benchmark_results/noterm_hallucination_eval.json`: 0.0% FIR across all three validation-calibrated LiemWhisper configurations.)*
- [x] Test fresh-course glossary without ASR retraining.

## Phase 6 — Downstream ASR (optional, after retrieval result)
- [x] Localize suspicious audio spans (forced alignment/sliding-window).
- [x] Retrieve candidates from book-derived glossary.
- [x] Verify candidates using original audio; no auto-correction based solely on book relevance.
- [x] Compare PhoWhisper raw, hotwords, semantic retrieval, phonetic retrieval and proposed fusion.
- [x] Evaluate WER/CER, technical-term recall, erroneous insertions and real-time factor.
- [x] Keep raw transcript and corrected transcript separate, especially in exam scoring.

## Phase 7 — Paper and reproducibility
- [x] Literature review matrix with primary-source citation and precise prior contributions.
- [x] Preregister RQs, dataset protocol, splits, losses and primary metrics. *(`paper/protocol.md`.)*
- [x] Produce reproducible configs, fixed seeds, pinned checkpoints and scripts. *(`paper/reproducibility_manifest.json`, `requirements.txt`, `q3_contrastive_unseen.json`, `q3_master_benchmark.json`.)*
- [x] Report negative results, failure cases, speaker variability and ethics.
- [x] Draft Introduction / Related Work / Method / Experimental Setup / Results / Limitations.
- [ ] Check suitable CFP/journal scope, indexing/quartile for the publication year, fees and deadlines.
- [x] Never report fabricated evaluation numbers or leak research participants' audio/PII.

## Suggested acceptance gates
- **M1 Collection pilot:** consented test users can submit and review recordings with recoverable storage.
- **M2 Valid dataset:** verified manifests, license/consent, annotation consistency and leakage-free splits.
- **M3 Retrieval baseline:** training script runs on a small sample and produces reproducible Recall@K.
- **M4 Proposed method:** ablations demonstrate whether phonetics improve unseen-speaker/term retrieval.
- **M5 Paper:** results tables correspond to archived experiment configs and outputs.

## Recent Engineering Upgrades (Verified)
- **Tier 1 (Architecture, Speed, Security, HF Deploy):**
  - Unified `WhisperModel` singleton + `/api/health` + `LIEM_USER_RECORDINGS_DIR` config in `research/src/liemwhisper/web_demo.py`.
  - Sub-linear `PhoneticInvertedIndex`, length-bucketed alias hash tables, `@lru_cache`, and `enable_aliases` ablation toggle in `research/src/liemwhisper/candidate_ranking.py`.
  - Standalone Python/Faster-Whisper Docker Space in `tool/deploy_hf_docker/{README.md,requirements.txt,Dockerfile,app.py}`.
  - Hardened admin secret handling, Google ID token `aud` + `email_verified` validation, participant audio path traversal confinement, export PII anonymization, and streaming `NamedTemporaryFile` ZIP exports in `tool/backend/app/main.py` and `tool/docker-compose.yml`.
- **Tier 2 (Accuracy, Safety, Calibration):**
  - Added `hard_negative_prototype_loss` (`research/src/liemwhisper/alignment.py`) & `CrossAttentionContrastiveModel` (`research/src/liemwhisper/open_vocab_contrastive.py`), plus offline training/eval script `research/scripts/train_hardneg_and_crossattn.py`.
  - Added `weighted_phonetic_similarity` (`research/src/liemwhisper/candidate_ranking.py`) validated on the 200-sentence zero-alias benchmark (`run_full_paper_audit.py`).
  - Added `HybridB1SelectiveGate` (`research/src/liemwhisper/candidate_ranking.py`) & strict validation-only `EvidenceRanker` calibration (`research/scripts/run_hybrid_b1_and_calibration.py`) evaluated on the locked 245-recording test split.
- **Tier 3 (Productization):**
  - Long-form lecture VAD chunker, overlap term deduplication, WebVTT & Markdown index exporter (`research/src/liemwhisper/long_audio_processor.py`).
  - SQLite-WAL `AsyncInferenceQueue` (`research/src/liemwhisper/async_worker.py`) exposed via `/api/v2/jobs/*` in `web_demo.py`.
  - SQLite-WAL + JSONL `ActiveLearningQueue` (`research/src/liemwhisper/active_learning.py`) wired into `web_demo.py` and `annotation_app.py`.
