# Ethics, Data Governance SOP, and Datasheet for Datasets — LiemWhisper

> **Institutional Review Status (Honest Disclosure):** Formal Institutional Review Board (IRB) / university research-ethics protocol sign-off at **FPT University (Ho Chi Minh City)** is currently **pending departmental approval** (`IRB Protocol ID: pending institutional assignment`). No fabricated IRB approval number is claimed. All technical informed-consent, pseudonymization, withdrawal/deletion, and PII-scrubbing controls described below are implemented in `tool/backend` and `research/scripts/clean_dataset_for_q3.py`.

This document combines the **LiemWhisper Human-Subjects Ethics & PII Governance Standard Operating Procedure (SOP)** with a **Datasheet for Datasets** following Gebru et al. (2021) and **NLP Data Statement** disclosures following Bender and Friedman (2018).

---

## Part I: Ethics, Consent, Retention, and PII Governance SOP

### 1. Institutional Status & Scope
- **Institutional Affiliation:** Department of Software Engineering & Department of Information Technology, FPT University, Ho Chi Minh City, Vietnam.
- **Current Regulatory Status:** Internal departmental ethics/IRB-equivalent documentation and consent workflows have been prepared and technically enforced in software, while **formal FPTU IRB protocol ID issuance remains pending departmental sign-off** prior to any broad external multi-cohort public release.
- **Public Repository Boundary:** Raw recordings, student identifiers (`MSSV`), email addresses, IP logs, and raw survey responses are **strictly excluded** from version control (`.gitignore` + private storage separation). Only anonymized identifiers (`SPK_001..SPK_136`, `SPK_<sha256[:10]>`, `S01..S10`) and derived aggregate statistics are permitted in research manifests or manuscripts.

### 2. Informed Consent & Voluntariness (Implemented in `tool/client` & `tool/backend`)
- **Explicit Opt-In Consent:** Before accessing any recording prompt or microphone stream, `tool/client/app/page.tsx` presents a Vietnamese briefing card explaining the research purpose (Vietnamese–English technical ASR and terminology retrieval), estimated duration, data handling, and voluntary participation. Both `/api/v1/participants` and `/api/v1/participants/onboard` in `tool/backend/app/main.py` reject registration with `HTTP 400` unless `consent=true` is explicitly affirmed and stored alongside `consent_version` (e.g., `"v1.0"`) and UTC timestamp (`consent_at`).
- **Grade Independence:** Participation is strictly voluntary and decoupled from course grades or academic evaluation in Software Testing (SWT) or any other FPT University course.
- **Co-Author Pilot Disclosure (`benchmark_200`):** The 200-sentence cross-domain evaluation (`benchmark_200_anonymized.csv`) was recorded by two co-authors (`S01`, `S02`) for exploratory cross-domain testing. Manuscripts must explicitly disclose this non-blinded co-author provenance and treat multi-speaker independent recruitment as a prerequisite for external generalization claims.

### 3. Right to Withdraw & Cascade Deletion (`POST /api/v1/participants/withdraw`)
- Authenticated participants may withdraw consent at any point via the client interface (`handleWithdraw()`), which calls `POST /api/v1/participants/withdraw` in `tool/backend/app/main.py`.
- Withdrawal executes immediate cascade removal across backend records:
  1. Unlinks local audio files (`STORAGE == "local"`) or enqueues persistent Google Drive deletion tombstones in `drive_sync_jobs` (`STORAGE == "sql_drive"` or `drive_file_id` present).
  2. Deletes binary blobs from `recording_audio`, rows from `recordings`, delivery records from `email_deliveries`, and the participant record from `participants`.
- Derived anonymized research splits are version-stamped (`gold_with_asr_v2_clean.csv`) so withdrawn recordings can be excluded from future training/benchmark releases prior to archival DOI minting.

### 4. Authentication, Access Control, and Export PII Scrubbing
Implemented across `tool/backend/app/auth.py`, `tool/backend/app/main.py`, and `tool/deploy_hf_docker/app.py`:
- **Role-Based Access Control (RBAC):**
  - *Participants:* Authenticated strictly by SHA-256 token hash (`participant_login` in `auth.py`); public `participant_code` cannot be used to authenticate or impersonate another user.
  - *Google OAuth 2.0 Verification:* `_validate_google_payload()` fails closed (`HTTP 503`) when `GOOGLE_CLIENT_ID` is unconfigured, enforces strict `aud` audience matching (`HTTP 401`) and `email_verified`, and restricts organizational onboarding where configured.
  - *Administrators / Reviewers:* Authenticated via short-lived opaque session tokens (`admin_sessions`, 8-hour TTL, DB-backed brute-force cooldown after 5 failed attempts in `auth_rate_limit`); raw static admin keys are rejected on ordinary admin endpoints.
- **Export Pseudonymization & Approval Gating (`tool/backend/app/main.py`):**
  - `get_approved_dataset_rows()` exports **strictly** `WHERE r.status = 'approved'` (never pending or rejected submissions) and synced files in `sql_drive` mode.
  - `_build_export_manifest_item()` and `_build_export_manifest_csv()` strip `participant_id`, raw `participant_code` (which can embed institutional student IDs), `storage_key`, and `drive_file_id`, replacing them with a salted SHA-256 pseudonym `speaker_id = SPK_<sha256[:10]>` via `pseudonymize_speaker_id()`.
  - `anonymize_survey_for_export()` removes direct PII and quasi-identifiers (`_PII_SURVEY_KEYS`: `client_ip`, `user_agent`, `email`, `name`, `student_id`, `participant_code`, `class_name`, `referring_lecturer`, `birth_year`, `google_id`) while retaining aggregate acoustic/linguistic covariates (`accent_region`, `english_level`, `academic_year`, `microphone`, `environment`).
- **Offline Dataset Cleaning (`research/scripts/clean_dataset_for_q3.py`):**
  - Preserves `Data/gold_with_asr_v1.csv` as an immutable checksummed raw snapshot (`SHA-256: 5e7a27774bdf0a1e7bd7ca5bd746318579426e0d59fae6686105c097e5ae66a2`).
  - Produces `Data/gold_with_asr_v2_clean.csv` (`SHA-256: 5c9b4d58341c9c93a8cb1743236d1a345f5b3317a3fa20e5e7ef0480ad45b217`), removing the `speaker_name` column entirely and deterministically pseudonymizing all 136 speaker IDs to `SPK_001..SPK_136`.
  - Produces `Data/benchmark_200_anonymized.csv`, replacing real given names with `S01` and `S02`.
- **Inference & Upload Guardrails (`tool/backend/app/main.py`, `tool/deploy_hf_docker/app.py`):**
  - Enforces a 15 MB audio upload cap (`MAX_AUDIO_UPLOAD_BYTES = 15728640`, `HTTP 413`), magic-byte/MIME validation (`WebM`, `MP4`, `WAV`, `OGG`), explicit CORS origins (no wildcard `*.vercel.app` fallback), and per-IP sliding-window rate limiting (`HF_RATE_LIMIT_PER_MIN = 30`, `HTTP 429`) on the public Hugging Face Space.

### 5. Retention, Deletion, and Copyright Policy
- **Retention Schedule:** Raw audio and consent audit logs are retained solely on private research storage for the duration of the capstone/journal review cycle plus a 5-year academic reproducibility window (or deleted immediately upon withdrawal request). Operational `client_ip` and `user_agent` telemetry stored for anti-spam auditing are never included in research exports and are scheduled for purge upon collection freeze.
- **Terminology & Syllabus Rights:** The 253-term domain taxonomy (`glossary_taxonomy_v1.json`) extracts short canonical technical terms and researcher-authored Vietnamese–English definitions aligned with public software testing terminology standards (Ammann & Offutt, 2016; ISO/IEC/IEEE 29119-1:2022; ISTQB CTFL v4.0.1 open syllabus) without redistributing copyrighted textbook prose.

---

## Part II: Datasheet for Datasets (Gebru et al., 2021; Bender & Friedman, 2018)

### 1. Motivation
- **Purpose:** Enable reproducible evaluation of Vietnamese–English code-switched spoken technical term retrieval, cross-lingual grapheme-to-phoneme (G2P) alignment, and safety-gated post-ASR correction in software engineering education.
- **Creators & Funding:** LiemWhisper Research Group (Le Quoc Khanh, Le Quoc Khoa, Dinh Khanh Thanh Trung, Nguyen Trung Nghia, Truong Long), FPT University, Ho Chi Minh City, Vietnam. Conducted as undergraduate capstone research without external commercial sponsorship.

### 2. Composition
The Q3-audited data suite comprises four distinct artifacts stored outside public Git:

1. **Primary Oral-Exam Corpus (`Data/gold_with_asr_v2_clean.csv`):**
   - **Scale:** `2,096` utterances (`27,957.0 s` / `7.77 hours` of 16 kHz mono 16-bit PCM WAV; mean `13.34 s`, min `3.30 s`, max `44.58 s`) across `15` Software Testing oral-exam prompts (`Q01–Q15`) and `136` unique pseudonymized speakers (`SPK_001..SPK_136`).
   - **Speaker-Disjoint Splits:**
     - `train`: `1,543` total (`1,429` `clean_gold`), `98` unique speakers, `20,860.3 s` (`5.79 h`).
     - `val`: `308` total (`304` `clean_gold`), `20` unique speakers, `3,954.4 s` (`1.10 h`).
     - `test`: `245` total (`235` `clean_gold`), `18` unique speakers, `3,142.4 s` (`0.87 h`).
     - Cross-split speaker overlap: **0 speakers** (`S_train ∩ S_val = S_train ∩ S_test = S_val ∩ S_test = ∅`).
   - **Data Quality & Audit Breakdown (`Data/dataset_cleaning_audit.json`):**
     - `clean_gold`: `1,968` (`1,429` train / `304` val / `235` test).
     - `corrupted_empty_label_excluded`: `88` (`81` train / `1` val / `6` test: `REC_0247` truncated, `REC_0907/0910/0915/0916` unedited raw ASR with empty `gold_terms`, and `REC_2032` cross-prompt `Q10`/`Q11` mismatch).
     - `pending_review_flagged`: `40` (`33` train / `3` val / `4` test with `review_status = double_annotation_pending_review`).
   - **Acoustic Quality Flags (`quality_flag` across 2,096 rows):** `normal` (`1,849`), `noisy` (`163`), `truncated` (`29`), `muffled` (`26`), `clipped` (`17`), `low_volume` (`8`), `unintelligible` (`4`).
   - **Annotation Provenance & Inter-Annotator Agreement (`Data/annotator_assignments/iaa_qc_report.json`):**
     - `898` `single_annotated_A`, `897` `single_annotated_B`, `260` `verified_consensus`, `40` `double_annotation_pending_review`, `1` `adjudicated_qc`.
     - Double-annotation QC audit (`n = 300`): `256` exact consensus (`85.33%`), `44` disagreements; mean word agreement `89.34%`, mean character agreement `91.86%`, mean term Jaccard `87.78%`.
     - Taxonomy Cohen's $\kappa = 0.8713$ ($P_o = 0.9000, P_e = 0.2229$, *Almost Perfect Agreement*, 6 classes); binary term-presence $\kappa = 0.1321$ ($P_o = 0.9200, P_e = 0.9078$, *Slight*, reflecting severe prevalence imbalance where $>90\%$ of recordings contain terms).
2. **Cross-Domain Student Pilot (`Data/benchmark_200_anonymized.csv`):**
   - `200` prompted Vietnamese–English code-switched sentences across `2` co-author speakers (`S01`: 100 utterances in Software Architecture, API Design, MLOps; `S02`: 100 utterances in Speech Processing and Software Testing), anonymized from `benchmark_200_khoa_nghia.csv`.
3. **No-Term Negative Control (`Data/benchmark_100_noterm_vn.csv`):**
   - `100` Vietnamese spoken utterances (`NT_001..NT_100`, `10` synthetic speaker IDs `S01..S10`, `expected_terms = ""`) across university life and general software conversation, programmatically verified via `ExactMatchingBaseline` to contain **0 hits** on both reference `sentence` and simulated `raw_asr_input` across all `253` canonical taxonomy terms.
4. **Domain Taxonomy (`research/taxonomy/glossary_taxonomy_v1.json` & `Data/glossary_taxonomy_v1.json`):**
   - `253` canonical English IT/software terms distributed across `8` categories: `Software Architecture and Security` (`101`), `Machine Learning and Data Engineering` (`46`), `Testing Levels and Types` (`29`), `Quality and Metrics` (`21`), `Audio and Speech Processing` (`20`), `Supporting Processes and Tools` (`15`), `Testing Techniques` (`11`), `Testware` (`10`).

### 3. Collection Process & Preprocessing
- Browser-based recording (`MediaRecorder` WebM/MP4/OGG/WAV) uploaded to FastAPI backend, validated for magic bytes and `<=15 MB` size, stored with SHA-256 integrity hashes, and converted off-line to standardized 16 kHz mono 16-bit PCM WAV (`Data/wav_16k`) without overwriting raw archives.
- Human annotators transcribed **verbatim spoken text** (`verbatim_transcript`, distinct from `prompt_text`) alongside spoken English `gold_terms` and `gold_categories`.

### 4. Recommended Uses, Limitations, and Distribution
- **Intended Use:** Academic benchmarking of Vietnamese–English technical code-switched ASR, zero-shot spoken-term retrieval, cross-lingual phonetic alignment, and hallucination-safe post-ASR gating.
- **Out-of-Scope / Misuse Prohibitions:** Must **not** be used for automated high-stakes student oral exam grading without human verification, speaker identification/voice-biometric profiling, or commercial redistribution without explicit renewed participant consent and formal institutional sign-off.
- **Distribution & Maintenance:** Research code is licensed under `Apache-2.0` (`LICENSE`) with citation metadata in `CITATION.cff`. Controlled data access for qualified researchers is contingent upon completion of formal FPTU IRB sign-off and signed non-redistribution/non-reidentification terms.
