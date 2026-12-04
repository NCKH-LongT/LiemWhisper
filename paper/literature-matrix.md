# Comparative Literature Matrix (Aligned 1:1 with `Bib_references.bib`)

> **Provenance & Audit Fixes:** All 54 entries in this matrix map **1:1** to verified records in [`Bib_references.bib`](Bib_references.bib) (checked against Crossref, OpenAlex, ACL Anthology, PMLR, JMLR, and arXiv). Misattributions present in earlier drafts—specifically `"Seon et al. (2025)"` for *RECAST* (corrected to **Mittal et al., 2025**) and `"Peng et al. (2024)"` for *CB-Whisper* (corrected to **Li et al., 2024**)—have been removed. Grey-literature web documents without Crossref/OpenAlex records (such as the ISTQB CTFL v4.0.1 syllabus PDF, whose historical `.bib` citation was also misused for code-switching ubiquity) and pre-DOI Soviet translations (Levenshtein, 1966) are grounded via verified archival works (`ammann2016introduction`, `wagner1974string`, `navarro2001guided`) or cited as prose URL footnotes where appropriate.

---

## 1. Foundation Speech Recognition & Multilingual / Vietnamese ASR (11 Entries)

| Key | Authors & Year | Venue / Identifier | Core Method / Contribution | Role & Comparison in LiemWhisper |
| :--- | :--- | :--- | :--- | :--- |
| `radford2023robust` | Radford et al. (2023) | ICML 2023 (PMLR v202) | Whisper multilingual encoder-decoder ASR trained on 680k hours of weak supervision. | Frozen Stage 1 ASR backbone (`whisper-small`) and Stage 2 frozen acoustic encoder (`whisper-tiny`); baseline `B0` and prompt baseline `B1`. |
| `le2024phowhisper` | Le et al. (2024) | ICLR 2024 Tiny Papers | Fine-tunes Whisper on 844 hours of multi-accent Vietnamese speech across five model scales. | Mandatory Vietnamese-specialized baseline (`PhoWhisper-small`) and `PhoWhisper-small + System P` comparison evaluating monolingual adaptation vs. English term loss. |
| `gulati2020conformer` | Gulati et al. (2020) | INTERSPEECH 2020 | Convolution-augmented Transformer combining local CNN inductive bias and global self-attention. | Foundational speech encoder architecture motivating frame-level acoustic modeling and downstream contextual adapter architectures. |
| `baevski2020wav2vec` | Baevski et al. (2020) | NeurIPS 2020 (v33) | Self-supervised contrastive masked latent speech representation learning (`wav2vec 2.0`). | Background speech SSL backbone contrasting unsupervised acoustic pretraining against frozen Whisper embeddings. |
| `hsu2021hubert` | Hsu et al. (2021) | IEEE/ACM TASLP 2021 | Masked prediction of discrete hidden acoustic units (`HuBERT`) for robust speech representation learning. | Contextualizes self-supervised frame representation learning vs. weakly supervised multilingual Whisper encoders. |
| `babu2022xlsr` | Babu et al. (2022) | INTERSPEECH 2022 | Large-scale cross-lingual speech pretraining (`XLS-R`) across 128 languages. | Motivates cross-lingual acoustic transfer under low-resource multilingual conditions. |
| `pratap2024scaling` | Pratap et al. (2024) | JMLR 2024 (v25) | Massively Multilingual Speech (`MMS`) scaling ASR and forced alignment to 1,000+ languages. | Benchmark context for multilingual acoustic coverage vs. specialized domain technical terminology recognition. |
| `luong2016vivos` | Luong & Vu (2016) | WLSI/OIAF4HLT 2016 | Introduces the 15-hour open `VIVOS` Vietnamese speech corpus and Kaldi baseline. | Establishes standard read-speech Vietnamese ASR benchmarking prior to domain code-switched corpora. |
| `do2022vlsp` | Do (2022) | VNU J. Sci. CSCE 2022 | Overview of the `VLSP 2021` Vietnamese ASR shared task covering multi-domain and spontaneous speech. | Establishes community Vietnamese ASR benchmark conventions; highlights lack of technical English code-switching evaluation. |
| `leduc2024vietmed` | Le-Duc (2024) | LREC-COLING 2024 | Introduces `VietMed`, a real-world Vietnamese medical ASR dataset with specialized clinical vocabulary. | Closest domain-specialized Vietnamese ASR dataset; motivates specialized terminology evaluation over generic WER. |
| `vu2026vietnamese` | Vu et al. (2026) | Findings EACL 2026 | Comprehensive empirical revisit of Vietnamese ASR benchmarks and foundation model generalization. | Recent 2026 benchmark reference contextualizing PhoWhisper/Whisper behavior on Vietnamese speech. |

---

## 2. Code-Switching ASR & Vietnamese Code-Switched Speech (6 Entries)

| Key | Authors & Year | Venue / Identifier | Core Method / Contribution | Role & Comparison in LiemWhisper |
| :--- | :--- | :--- | :--- | :--- |
| `sitaram2019survey` | Sitaram et al. (2019) | arXiv:1904.00784 | Comprehensive survey of intra- and inter-sentential code-switched speech and NLP challenges. | Frames core challenges of matrix/embedded language asymmetry, acoustic divergence, and data scarcity. |
| `lyu2015seame` | Lyu et al. (2015) | Lang. Resour. Eval. 2015 | Introduces the `SEAME` conversational Mandarin–English code-switching corpus in Southeast Asia. | Primary regional code-switching ASR benchmark motivating intra-sentential evaluation metrics. |
| `lovenia2022ascend` | Lovenia et al. (2022) | LREC 2022 | Introduces `ASCEND`, a spontaneous Chinese–English multi-turn conversational code-switching dataset. | Demonstrates code-switching degradation on foundation ASR and multi-accent Asian English realization. |
| `nguyen2026vimedcss` | Nguyen et al. (2026) | LREC 2026 | `ViMedCSS`: 34.5-hour (16,576 utterances) Vietnamese–English medical code-switching speech benchmark. | Closest 2026 Vietnamese technical CS-ASR benchmark; confirms monolingual models miss embedded English terms while multilingual models balance CS accuracy. |
| `anh2025tspc` | Tran Nguyen Anh et al. (2025) | arXiv:2509.05983 | `TSPC`: two-stage Speech-to-Phone then Phone-to-Text architecture bridging Vietnamese and English phonemes. | Contrasts explicit phonetic-bridge end-to-end ASR decoding against LiemWhisper's decoupled retrieval + non-destructive selective gating. |
| `nguyen2020phobert` | Nguyen & Nguyen (2020) | Findings EMNLP 2020 | Pre-trained Vietnamese language model (`PhoBERT`) trained on large-scale Vietnamese corpora. | Explains strong native Vietnamese syntactic modeling vs. fragility on unadapted foreign technical loanwords. |

---

## 3. Contextual Biasing, Keyword Spotting & Post-ASR Error Correction (15 Entries)

| Key | Authors & Year | Venue / Identifier | Core Method / Contribution | Role & Comparison in LiemWhisper |
| :--- | :--- | :--- | :--- | :--- |
| `pundak2018clas` | Pundak et al. (2018) | IEEE SLT 2018 | `CLAS` (Contextual Listen, Attend and Spell): attention-based contextual phrase biasing in E2E ASR. | Foundational neural contextual biasing baseline; requires joint ASR retraining unlike LiemWhisper's decoupled glossary index. |
| `bruguier2019phoebe` | Bruguier et al. (2019) | IEEE ICASSP 2019 | `Phoebe`: pronunciation-aware phonetic embeddings for contextual ASR biasing. | Supports phonetic representation of rare bias phrases; motivates cross-lingual phonetic similarity over pure grapheme matching. |
| `sun2021tcpgen` | Sun et al. (2021) | IEEE ASRU 2021 | `TCPGen`: prefix-tree-constrained pointer generator for biasing rare words during E2E decoding. | Key contextual biasing paradigm motivating trie/prefix constraints and motivating LiemWhisper's over-biasing HCR comparison. |
| `harding2023selective` | Harding et al. (2023) | INTERSPEECH 2023 | Selective biasing with trie-based contextual adapters to suppress false triggering in neural transducers. | Directly motivates selective acceptance gating to prevent over-biasing on native speech without target entities. |
| `futami2024phoneme` | Futami et al. (2024) | IEEE ICASSP 2024 | Extends `TCPGen` with phoneme-aware subword encoding and CTC phoneme queries. | Highlights effectiveness of phonetic signals when orthography diverges from pronunciation. |
| `he2025parco` | He et al. (2025) | IEEE ASRU 2025 | `PARCO`: phoneme-augmented contextual ASR using contrastive entity disambiguation. | Directly aligns with LiemWhisper's joint use of contrastive disambiguation and phonetic alignment on confusable entities. |
| `li2024cbwhisper` | Li et al. (2024) | LREC-COLING 2024 | `CB-Whisper`: TTS-driven open-vocabulary keyword spotting combined with Whisper prompt biasing *(corrected from `"Peng et al."`)*. | Direct Whisper contextual-biasing reference; contrasts TTS-synthesized KWS + prompting against LiemWhisper's frozen-Whisper + G2P + acoustic gating. |
| `mittal2025recast` | Mittal et al. (2025) | Findings EMNLP 2025 | `RECAST`: retrieval-augmented contextual ASR via decoder-state keyword spotting without audio exemplars *(corrected from `"Seon et al."`)*. | Nearest decoder-retrieval contextual ASR comparison; motivates decoder/acoustic evidence verification over prompt-only injection. |
| `peng2023prompting` | Peng et al. (2023) | INTERSPEECH 2023 | Prompting Whisper for zero-shot speech task generalization and contextual steering. | Grounds `B1` Whisper glossary-prompting baseline (and explains prompt length/hallucination trade-offs). |
| `shin2022learning` | Shin et al. (2022) | INTERSPEECH 2022 | Audio–text agreement learning for open-vocabulary keyword spotting (`KWS`). | Direct methodological precursor for LiemWhisper Stage 2 audio–text keyword retrieval. |
| `ma2023generative` | Ma et al. (2023) | arXiv:2307.04172 | Evaluates generative LLMs for post-ASR error correction over N-best hypotheses. | Demonstrates hallucination/over-correction risks of text-only LLM rewriting without acoustic verification. |
| `chen2023hyporadise` | Chen et al. (2023) | NeurIPS 2023 (v36) | `HyPoradise`: open benchmark and baselines for generative LLM-based post-ASR error correction. | Motivates benchmarking neural/LLM post-ASR error correction (`NeuralErrorCorrector` / LLM EC) on both F1 and HCR. |
| `lewis2020bart` | Lewis et al. (2020) | ACL 2020 | `BART`: denoising sequence-to-sequence pre-trained transformer. | Representative Seq2Seq post-ASR error correction architecture contrasted against conservative non-destructive gating. |
| `raffel2020exploring` | Raffel et al. (2020) | JMLR 2020 (v21) | `T5` unified text-to-text transformer (`t5-small`). | Serves both as frozen Stage 2 text encoder ($d=512$) and as backbone for `NeuralErrorCorrector` (`B3-T5` LoRA baseline). |
| `hu2022lora` | Hu et al. (2022) | ICLR 2022 | `LoRA`: low-rank adaptation of frozen large pretrained transformers. | Used for parameter-efficient `NeuralErrorCorrector` (`T5-LoRA`) and end-to-end Whisper-LoRA fine-tuning baseline (`train_liemwhisper.py`). |

---

## 4. Contrastive Audio-Text Learning & Vector Retrieval (7 Entries)

| Key | Authors & Year | Venue / Identifier | Core Method / Contribution | Role & Comparison in LiemWhisper |
| :--- | :--- | :--- | :--- | :--- |
| `oord2018cpc` | Oord et al. (2018) | arXiv:1807.03748 | Introduces InfoNCE loss in Contrastive Predictive Coding (`CPC`). | Theoretical basis for LiemWhisper's symmetric InfoNCE and prototype contrastive objectives (`alignment.py`). |
| `khosla2020supcon` | Khosla et al. (2020) | NeurIPS 2020 (v33) | Supervised Contrastive Learning (`SupCon`) handling multiple positives per class inside a batch. | Directly motivates prototype cross-entropy and multi-positive contrastive training when $B > K$ to prevent in-batch false-negative collisions. |
| `radford2021clip` | Radford et al. (2021) | ICML 2021 (PMLR v139) | Dual-encoder `CLIP` contrastive alignment with learnable logit temperature scaling onto $\mathbb{S}^{d-1}$. | Direct blueprint for Stage 2 dual-encoder projection + learnable `logit_scale` multiplication (`open_vocab_contrastive.py`). |
| `guzhov2022audioclip` | Guzhov et al. (2022) | IEEE ICASSP 2022 | `AudioCLIP`: extends tri-modal CLIP alignment to audio, text, and vision. | Early cross-modal audio–text contrastive reference for shared embedding retrieval. |
| `elizalde2023clap` | Elizalde et al. (2023) | IEEE ICASSP 2023 | `CLAP`: contrastive language–audio pretraining for zero-shot audio concept retrieval. | Primary zero-shot audio–text dual-encoder paradigm adapted in Stage 2 from environmental sound to spoken technical terms. |
| `ao2022speecht5` | Ao et al. (2022) | ACL 2022 | `SpeechT5`: unified-modal encoder-decoder pretraining with shared speech/text representations. | Nearest shared speech–text representation baseline contrasted against frozen-backbone projection alignment. |
| `johnson2021faiss` | Johnson et al. (2021) | IEEE Trans. Big Data 2021 | `FAISS`: exact and approximate GPU/CPU inner-product similarity search. | Powers sub-millisecond `IndexFlatIP` glossary lookup in Stage 2 retrieval (`FaissTermRetriever`). |

---

## 5. Cross-Lingual G2P, Edit Distance & Vietnamese–English Phonology (7 Entries)

| Key | Authors & Year | Venue / Identifier | Core Method / Contribution | Role & Comparison in LiemWhisper |
| :--- | :--- | :--- | :--- | :--- |
| `wagner1974string` | Wagner & Fischer (1974) | J. ACM 1974 (v21) | Dynamic programming algorithm for optimal string-to-string edit distance. | Algorithmic foundation for lexical/phonetic edit distance and `weighted_phonetic_similarity` substitution costs. |
| `navarro2001guided` | Navarro (2001) | ACM Comput. Surv. 2001 | Comprehensive survey of approximate string matching and Levenshtein edit distance bounds. | Archival reference formalizing normalized Levenshtein edit distance and weighted alignment metrics (`Sim_lex`, `Sim_seq`). |
| `monge1996field` | Monge & Elkan (1996) | KDD 1996 | Token-level asymmetric best-match field alignment algorithm (`Monge-Elkan`). | Directly implemented in `token_alignment_similarity` ($\text{Sim}_{\text{tok}}$) for multi-word code-switched term alignment. |
| `mortensen2018epitran` | Mortensen et al. (2018) | LREC 2018 | `Epitran`: rule-based multilingual grapheme-to-phoneme (G2P) conversion to IPA. | Benchmark multilingual G2P framework contrasted against LiemWhisper's cross-lingual Vietnamese–English loanword skeleton rules. |
| `kirby2011vietnamese` | Kirby (2011) | J. Int. Phon. Assoc. 2011 | Authoritative phonetic description of Hanoi Vietnamese consonants, vowels, syllable structure, and tones. | Grounds LiemWhisper's consonant/vowel equivalence classes and diacritic-stripping phonetic skeleton rules. |
| `nguyen2008prosodic` | Nguyen et al. (2008) | J. Phonetics 2008 (v36) | Empirical study of Vietnamese L1 prosodic and phonological transfer into English L2 realization. | Explains systematic vowel/coda substitutions and stress flattening in Vietnamese-accented English technical terms. |
| `kang2016french` | Kang et al. (2016) | AMP 2016 (v2) | Phonological analysis of European loanword adaptation into Vietnamese syllable/coda phonotactics. | Explains syllable epenthesis, cluster simplification, and coda adaptation observed in ASR transliterations (e.g., *Code Coverage* $\to$ *"code code gray"*). |

---

## 6. Evaluation, Statistical Inference, Data Governance & Software Testing (8 Entries)

| Key | Authors & Year | Venue / Identifier | Core Method / Contribution | Role & Comparison in LiemWhisper |
| :--- | :--- | :--- | :--- | :--- |
| `bisani2004bootstrap` | Bisani & Ney (2004) | IEEE ICASSP 2004 | Nonparametric bootstrap confidence intervals for ASR WER comparison. | Foundation for paired bootstrap significance testing in `PairedBootstrapTester`. |
| `liu2020blockwise` | Liu & Peng (2020) | INTERSPEECH 2020 | Blockwise bootstrap resampling accounting for speaker/utterance correlation in ASR evaluation. | Directly motivates LiemWhisper's **speaker-clustered** paired bootstrap ($B=2{,}000$ resamples across speaker clusters). |
| `cohen1960coefficient` | Cohen (1960) | Educ. Psychol. Meas. 1960 | Chance-corrected nominal inter-annotator agreement coefficient ($\kappa$). | Used to audit double-annotation consistency (`iaa_qc_report.json`: taxonomy $\kappa = 0.8713$, term-presence $\kappa = 0.1321$). |
| `landis1977measurement` | Landis & Koch (1977) | Biometrics 1977 | Standard qualitative interpretation bands for Cohen's $\kappa$ (*Slight* to *Almost Perfect*). | Grounds interpretation of `iaa_qc_report.json` agreement values and prevalence paradox under high term density. |
| `holm1979simple` | Holm (1979) | Scand. J. Stat. 1979 | Holm–Bonferroni sequentially rejective step-down multiplicity correction controlling FWER. | Applied across all pairwise baseline hypothesis tests ($p \ge 1/(B+1)$, two-sided family-wise $\alpha=0.05$). |
| `gebru2021datasheets` | Gebru et al. (2021) | Commun. ACM 2021 | Standardized `Datasheets for Datasets` framework covering provenance, ethics, composition, and maintenance. | Governs the structure of [`ethics_and_datasheet.md`](ethics_and_datasheet.md) and corpus governance disclosures. |
| `pedregosa2011scikit` | Pedregosa et al. (2011) | JMLR 2011 (v12) | `scikit-learn` machine learning library (`LogisticRegression`, `TfidfVectorizer`, metrics). | Powers validation-calibrated `EvidenceRanker.fit_on_data()` and `ContextualCompatibilityScorer` TF-IDF vectors. |
| `ammann2016introduction` | Ammann & Offutt (2016) | Cambridge Univ. Press 2016 | Authoritative textbook formalizing software testing criteria (equivalence partitioning, BVA, coverage, state transition). | Archival citation for the software testing domain taxonomy (`glossary_taxonomy_v1.json`) alongside public syllabus definitions. |

---

## 7. Paradigm Comparison Summary

| Paradigm | Representative Works | Acoustic Grounding | New Glossary Without ASR Retraining | Explicit Hallucination Brake (HCR / FIR Control) | Vietnamese–English Cross-Lingual Phonetics |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Frozen Monolithic / Vietnamese ASR** | `radford2023robust`, `le2024phowhisper`, `vu2026vietnamese` | Yes | No | N/A (misses OOV terms) | Partial / Monolingual prior bias |
| **Glossary Prompting** | `peng2023prompting`, `li2024cbwhisper` | Decode-time prior | Yes (token cap limited) | Weak (elevates HCR) | Grapheme/subword only |
| **Neural Contextual Biasing** | `pundak2018clas`, `sun2021tcpgen`, `harding2023selective`, `futami2024phoneme`, `he2025parco`, `mittal2025recast` | Yes | Requires adapter/bias training | Selective adapters (`harding2023selective`, `he2025parco`) | Mostly monolingual English/CJK |
| **Post-ASR Seq2Seq / LLM EC** | `lewis2020bart`, `raffel2020exploring`, `ma2023generative`, `chen2023hyporadise` | **No** (text-only) | Prompt-conditioned | Risk of fluent hallucination | Weak on severe diacritic transliterations |
| **Audio–Text Contrastive KWS** | `radford2021clip`, `elizalde2023clap`, `shin2022learning` | Yes | Yes | Top-$K$ scoring only | General audio / monolingual text |
| **LiemWhisper (Proposed Unified)** | This work | **Yes** (Stage 2 retrieval + $\Delta_{\text{acoustic}}$) | **Yes** (FAISS + Phonetic Inverted Index) | **Yes** (Val-calibrated gate + MWIS + Safe Retention) | **Yes** (VN–EN loanword G2P + weighted phonetic edit) |
