#!/usr/bin/env python3
"""
Q3 Benchmark A: Leakage-Free Speaker-Disjoint & Term-Disjoint Contrastive Retrieval
==================================================================================
Trains and evaluates three open-vocabulary audio-text retrieval architectures on
strictly cleaned, PII-scrubbed ``Data/gold_with_asr_v2_clean.csv`` (``clean_gold``
rows only):
  - Zero speaker overlap: ``S_train ∩ S_eval = ∅`` (97 train speakers vs 38 held-out
    val+test speakers; also sliced to the 18 locked test speakers).
  - Zero term leakage: ``T_train ∩ T_unseen = ∅`` (12 seen training terms vs 12 strictly
    unseen held-out terms; zero training utterances contain any unseen term).
  - Fixed Stage 2 math: ``prototype_cross_entropy_loss``, ``hard_negative_prototype_loss``,
    and live differentiable ``logit_scale`` multiplication (no ``.item()`` detach).

Models evaluated:
  (a) E0-ProtoCE: Dual-encoder MLP trained with prototype cross-entropy.
  (b) E0-HardNeg: Dual-encoder MLP with hard-negative prototype loss + multi-class
      text-prototype geometry regularization to prevent open-set calibration collapse.
  (c) CrossAttentionContrastiveModel: Term-conditioned multi-head cross-attention over
      real Whisper-Tiny active speech encoder frame sequences [N, 64, 384].

Outputs:
  - Data/features_contrastive_q3/ (cached Whisper-Tiny frames/pooled + T5-Small embs)
  - Data/models/contrastive_open_vocab/{q3_e0_protoce,q3_e0_hardneg,q3_cross_attn}.pt
  - Data/benchmark_results/q3_contrastive_unseen.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(r"d:\University\Capstone")
if not (ROOT / "Data").exists():
    ROOT = Path(__file__).resolve().parents[4]

SRC_DIR = ROOT / "Liem" / "LiemWhisper" / "research" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from liemwhisper.alignment import (
    hard_negative_prototype_loss,
    prototype_cross_entropy_loss,
)
from liemwhisper.baselines import TaxonomyManager
from liemwhisper.evaluation import TextNormalizer
from liemwhisper.open_vocab_contrastive import (
    AudioTextContrastiveModel,
    CrossAttentionContrastiveModel,
)

SEEN_TERMS_12 = [
    "Boundary Value Analysis",
    "Confirmation Testing",
    "Decision Table Testing",
    "Functional Testing",
    "Integration Testing",
    "Non-functional Testing",
    "Regression Testing",
    "System Testing",
    "Test Case",
    "Test Plan",
    "Test Suite",
    "Unit Testing",
]

UNSEEN_TERMS_12 = [
    "Bug Report",
    "Code Coverage",
    "Defect Life Cycle",
    "Equivalence Partitioning",
    "Load Testing",
    "Priority",
    "Requirement Traceability Matrix",
    "Sanity Testing",
    "Severity",
    "Smoke Testing",
    "Statement Coverage",
    "Stress Testing",
]


def parse_canonical_terms(raw_gt: Any, norm_map: Dict[str, str]) -> List[str]:
    """Canonicalize and deduplicate semicolon-delimited gold terms per utterance."""
    if pd.isna(raw_gt) or not str(raw_gt).strip():
        return []
    seen = set()
    out: List[str] = []
    for raw_t in str(raw_gt).split(";"):
        t_clean = raw_t.strip()
        if not t_clean:
            continue
        nt = TextNormalizer.normalize(t_clean)
        canon = norm_map.get(nt, t_clean)
        if canon not in seen:
            seen.add(canon)
            out.append(canon)
    return out


def extract_or_load_q3_features(
    manifest_df: pd.DataFrame,
    target_wavs: List[str],
    all_24_terms: List[str],
    taxonomy_terms_253: List[str],
    wav_dir: Path,
    feat_dir: Path,
    n_frames: int = 64,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Extract and cache Whisper-Tiny active speech frames/pooled embs and T5-Small term embs."""
    feat_dir.mkdir(parents=True, exist_ok=True)
    meta_path = feat_dir / "q3_features_meta.json"
    npz_path = feat_dir / "q3_audio_features.npz"
    text_npz_path = feat_dir / "q3_text_features.npz"

    need_audio = True
    if meta_path.is_file() and npz_path.is_file():
        meta_cached = json.loads(meta_path.read_text(encoding="utf-8"))
        cached_wavs = meta_cached.get("wav_files", [])
        if meta_cached.get("n_frames") == n_frames and set(target_wavs).issubset(set(cached_wavs)):
            need_audio = False

    if need_audio:
        from transformers import WhisperFeatureExtractor, WhisperModel

        print(f"[FeatureCache] Extracting Whisper-Tiny active speech frames ({n_frames}x384) for {len(target_wavs)} WAVs...", flush=True)
        fe = WhisperFeatureExtractor.from_pretrained("openai/whisper-tiny", local_files_only=True)
        w_model = WhisperModel.from_pretrained("openai/whisper-tiny", local_files_only=True)
        w_model.eval()

        wav_list = sorted(set(target_wavs))
        pooled_list: List[np.ndarray] = []
        frames_list: List[np.ndarray] = []
        dur_frames_list: List[int] = []
        t0 = time.perf_counter()

        for start in range(0, len(wav_list), batch_size):
            batch_files = wav_list[start : start + batch_size]
            batch_wavs: List[np.ndarray] = []
            batch_dur_frames: List[int] = []
            for wf in batch_files:
                wp = wav_dir / wf
                if wp.is_file():
                    wav, sr = sf.read(str(wp))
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
                else:
                    wav = np.zeros(16000, dtype=np.float32)
                df_cnt = min(1500, max(n_frames, int(round((len(wav) / 16000.0) * 50.0))))
                batch_wavs.append(wav)
                batch_dur_frames.append(df_cnt)

            inp = fe(batch_wavs, sampling_rate=16000, return_tensors="pt")
            with torch.no_grad():
                enc = w_model.encoder(inp.input_features).last_hidden_state.numpy()  # [B, 1500, 384]

            for b_i, df_cnt in enumerate(batch_dur_frames):
                active_enc = enc[b_i, :df_cnt, :]  # active speech span [df_cnt, 384]
                pooled_list.append(active_enc.mean(axis=0).astype(np.float32))
                sample_idx = np.linspace(0, df_cnt - 1, n_frames).astype(int)
                frames_list.append(active_enc[sample_idx].astype(np.float32))
                dur_frames_list.append(int(df_cnt))

            done_cnt = min(start + batch_size, len(wav_list))
            if done_cnt % 160 == 0 or done_cnt == len(wav_list):
                print(f"  [{done_cnt}/{len(wav_list)}] extracted in {time.perf_counter() - t0:.1f}s", flush=True)

        pooled_arr = np.stack(pooled_list, axis=0)
        frames_arr = np.stack(frames_list, axis=0)
        dur_arr = np.array(dur_frames_list, dtype=np.int32)
        np.savez_compressed(npz_path, pooled=pooled_arr, frames=frames_arr, dur_frames=dur_arr)
        meta_path.write_text(
            json.dumps({"wav_files": wav_list, "n_frames": n_frames, "count": len(wav_list)}, indent=2),
            encoding="utf-8",
        )
    else:
        meta_cached = json.loads(meta_path.read_text(encoding="utf-8"))
        wav_list = meta_cached["wav_files"]
        audio_npz = np.load(npz_path)
        pooled_arr = audio_npz["pooled"]
        frames_arr = audio_npz["frames"]
        dur_arr = audio_npz["dur_frames"]
        print(f"[FeatureCache] Loaded cached Whisper-Tiny features for {len(wav_list)} WAVs.", flush=True)

    need_text = True
    if text_npz_path.is_file() and (feat_dir / "text_terms_meta.json").is_file():
        t_npz = np.load(text_npz_path, allow_pickle=False)
        if "terms_24" in t_npz and "terms_253" in t_npz and "prompt_ids" in t_npz:
            t24 = json.loads((feat_dir / "text_terms_meta.json").read_text(encoding="utf-8"))
            if (
                t24.get("tokenizer_source") == "neural_corrector_t5_lora_validated"
                and t24.get("all_24_terms") == all_24_terms
                and t24.get("taxonomy_terms_253") == taxonomy_terms_253
                and len(np.unique(np.round(t_npz["terms_24"], 5), axis=0)) == len(all_24_terms)
            ):
                need_text = False

    if need_text:
        from transformers import AutoModel, AutoTokenizer

        t5_tok_dir = ROOT / "Data" / "models" / "neural_corrector_t5_lora"
        print(f"[FeatureCache] Encoding canonical term & prompt embeddings via T5-Small (tokenizer: {t5_tok_dir})...", flush=True)
        tok = AutoTokenizer.from_pretrained(str(t5_tok_dir), local_files_only=True)
        sanity_ids = tok.encode("Boundary Value Analysis")
        assert tok.unk_token_id not in sanity_ids and len(sanity_ids) >= 4, f"Broken T5 tokenizer: {sanity_ids}"
        t5 = AutoModel.from_pretrained("google-t5/t5-small", local_files_only=True)
        t5.eval()

        def encode_texts(texts: List[str]) -> np.ndarray:
            outs = []
            for i in range(0, len(texts), 64):
                batch = texts[i : i + 64]
                inp = tok(batch, padding=True, truncation=True, max_length=128, return_tensors="pt")
                with torch.no_grad():
                    hs = t5.encoder(**inp).last_hidden_state
                    mask = inp.attention_mask.unsqueeze(-1).float()
                    pooled = (hs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
                    outs.append(pooled.numpy().astype(np.float32))
            return np.concatenate(outs, axis=0)

        embs_24 = encode_texts(all_24_terms)
        assert len(np.unique(np.round(embs_24, 5), axis=0)) == len(all_24_terms), "Degenerate term embeddings!"
        embs_253 = encode_texts(taxonomy_terms_253)

        prompt_tbl = manifest_df[["prompt_id", "prompt_text"]].drop_duplicates().sort_values("prompt_id")
        prompt_ids = prompt_tbl["prompt_id"].astype(str).tolist()
        prompt_texts = prompt_tbl["prompt_text"].astype(str).tolist()
        embs_prompts = encode_texts(prompt_texts)

        np.savez_compressed(
            text_npz_path,
            terms_24=embs_24,
            terms_253=embs_253,
            prompt_embs=embs_prompts,
            prompt_ids=np.array(prompt_ids),
        )
        (feat_dir / "text_terms_meta.json").write_text(
            json.dumps(
                {
                    "tokenizer_source": "neural_corrector_t5_lora_validated",
                    "all_24_terms": all_24_terms,
                    "taxonomy_terms_253": taxonomy_terms_253,
                    "prompt_ids": prompt_ids,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    else:
        t_npz = np.load(text_npz_path, allow_pickle=False)
        embs_24 = t_npz["terms_24"]
        embs_253 = t_npz["terms_253"]
        embs_prompts = t_npz["prompt_embs"]
        prompt_ids = t_npz["prompt_ids"].tolist()

    wav_to_idx = {wf: i for i, wf in enumerate(wav_list)}
    prompt_to_emb = {pid: embs_prompts[i] for i, pid in enumerate(prompt_ids)}
    return {
        "wav_to_idx": wav_to_idx,
        "pooled": pooled_arr,
        "frames": frames_arr,
        "dur_frames": dur_arr,
        "embs_24": embs_24,
        "embs_253": embs_253,
        "prompt_to_emb": prompt_to_emb,
    }


def score_ranking_metrics(
    sim_matrix: np.ndarray,
    cand_terms: List[str],
    gold_unseen_lists: List[List[str]],
    unseen_terms_order: List[str],
) -> Dict[str, Any]:
    """Compute Micro/Macro Recall@1/3/5 and MRR over deduplicated unseen occurrences."""
    term_to_col = {t: idx for idx, t in enumerate(cand_terms)}

    utt_r1, utt_r3, utt_r5, utt_mrr = [], [], [], []
    gold_counts: List[int] = []
    per_term = {t: {"occurrences": 0, "top1": 0, "top3": 0, "top5": 0, "rr_sum": 0.0} for t in unseen_terms_order}

    for i, gts in enumerate(gold_unseen_lists):
        if not gts:
            continue
        order = np.argsort(-sim_matrix[i], kind="stable")
        ranked_terms = [cand_terms[c] for c in order]
        rank_map = {t: r + 1 for r, t in enumerate(ranked_terms)}

        hits1 = sum(1 for g in gts if g == ranked_terms[0])
        hits3 = sum(1 for g in gts if g in ranked_terms[:3])
        hits5 = sum(1 for g in gts if g in ranked_terms[:5])
        rrs = [1.0 / rank_map[g] if g in rank_map else 0.0 for g in gts]

        n_g = len(gts)
        gold_counts.append(n_g)
        utt_r1.append(hits1 / n_g)
        utt_r3.append(hits3 / n_g)
        utt_r5.append(hits5 / n_g)
        utt_mrr.append(float(np.mean(rrs)))

        for g in gts:
            if g in per_term:
                r = rank_map.get(g, len(cand_terms) + 1)
                per_term[g]["occurrences"] += 1
                if r <= 1:
                    per_term[g]["top1"] += 1
                if r <= 3:
                    per_term[g]["top3"] += 1
                if r <= 5:
                    per_term[g]["top5"] += 1
                per_term[g]["rr_sum"] += (1.0 / r) if g in term_to_col else 0.0

    gc = np.array(gold_counts, dtype=float)
    tot_occ = float(np.sum(gc))

    def agg(vals: List[float]) -> Dict[str, float]:
        arr = np.array(vals, dtype=float)
        return {
            "macro": round(float(np.mean(arr) * 100.0), 2) if len(arr) else 0.0,
            "micro": round(float(np.sum(arr * gc) / tot_occ * 100.0), 2) if tot_occ > 0 else 0.0,
        }

    per_term_summary = {}
    for t, st in per_term.items():
        n = max(1, st["occurrences"])
        per_term_summary[t] = {
            "occurrences": st["occurrences"],
            "R@1_pct": round(st["top1"] / n * 100.0, 2),
            "R@3_pct": round(st["top3"] / n * 100.0, 2),
            "R@5_pct": round(st["top5"] / n * 100.0, 2),
            "MRR_pct": round(st["rr_sum"] / n * 100.0, 2),
        }

    return {
        "n_utterances": len(gold_counts),
        "total_unseen_occurrences": int(tot_occ),
        "candidate_pool_size": len(cand_terms),
        "R@1": agg(utt_r1),
        "R@3": agg(utt_r3),
        "R@5": agg(utt_r5),
        "MRR": agg(utt_mrr),
        "per_term": per_term_summary,
    }


def evaluate_dual_encoder_split(
    model: AudioTextContrastiveModel,
    eval_audio: np.ndarray,
    all_24_embs: np.ndarray,
    all_24_terms: List[str],
    unseen_12_terms: List[str],
    gold_unseen_lists: List[List[str]],
) -> Dict[str, Any]:
    term_to_idx = {t: i for i, t in enumerate(all_24_terms)}
    unseen_indices = [term_to_idx[t] for t in unseen_12_terms]
    model.eval()
    with torch.no_grad():
        z_a = model.audio_proj(torch.tensor(eval_audio, dtype=torch.float32)).numpy()
        z_t = model.text_proj(torch.tensor(all_24_embs, dtype=torch.float32)).numpy()
    z_a = z_a / np.linalg.norm(z_a, axis=1, keepdims=True)
    z_t = z_t / np.linalg.norm(z_t, axis=1, keepdims=True)

    sims_a = z_a @ z_t.T
    sims_b = z_a @ z_t[unseen_indices].T
    return {
        "setting_a_all_24_terms": score_ranking_metrics(sims_a, all_24_terms, gold_unseen_lists, unseen_12_terms),
        "setting_b_12_unseen_only": score_ranking_metrics(sims_b, unseen_12_terms, gold_unseen_lists, unseen_12_terms),
    }


def evaluate_cross_attn_split(
    model: CrossAttentionContrastiveModel,
    eval_frames: np.ndarray,
    all_24_embs: np.ndarray,
    all_24_terms: List[str],
    unseen_12_terms: List[str],
    gold_unseen_lists: List[List[str]],
    batch_size: int = 32,
) -> Dict[str, Any]:
    term_to_idx = {t: i for i, t in enumerate(all_24_terms)}
    unseen_indices = [term_to_idx[t] for t in unseen_12_terms]
    t_all = torch.tensor(all_24_embs, dtype=torch.float32)
    t_unseen = torch.tensor(all_24_embs[unseen_indices], dtype=torch.float32)

    model.eval()
    sims_a_list, sims_b_list = [], []
    with torch.no_grad():
        for i in range(0, len(eval_frames), batch_size):
            bf = torch.tensor(eval_frames[i : i + batch_size], dtype=torch.float32)
            sims_a_list.append(model.score_candidates(bf, t_all).numpy())
            sims_b_list.append(model.score_candidates(bf, t_unseen).numpy())
    sims_a = np.concatenate(sims_a_list, axis=0)
    sims_b = np.concatenate(sims_b_list, axis=0)
    return {
        "setting_a_all_24_terms": score_ranking_metrics(sims_a, all_24_terms, gold_unseen_lists, unseen_12_terms),
        "setting_b_12_unseen_only": score_ranking_metrics(sims_b, unseen_12_terms, gold_unseen_lists, unseen_12_terms),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--ca-epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hard-neg-weight", type=float, default=2.0)
    parser.add_argument("--top-k-hard", type=int, default=3)
    parser.add_argument("--n-frames", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    t_start = time.perf_counter()
    data_dir = ROOT / "Data"
    manifest_path = data_dir / "gold_with_asr_v2_clean.csv"
    tax_path = data_dir / "glossary_taxonomy_v1.json"
    wav_dir = data_dir / "wav_16k"
    feat_dir = data_dir / "features_contrastive_q3"
    model_dir = data_dir / "models" / "contrastive_open_vocab"
    out_path = data_dir / "benchmark_results" / "q3_contrastive_unseen.json"
    model_dir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tax = TaxonomyManager(str(tax_path))
    norm_map = tax.normalized_terms
    df = pd.read_csv(manifest_path)
    clean_df = df[df["audit_status"] == "clean_gold"].copy().reset_index(drop=True)
    clean_df["canon_terms"] = clean_df["gold_terms"].apply(lambda x: parse_canonical_terms(x, norm_map))

    all_24_terms = sorted(SEEN_TERMS_12 + UNSEEN_TERMS_12)
    assert len(set(SEEN_TERMS_12) & set(UNSEEN_TERMS_12)) == 0
    assert len(all_24_terms) == 24
    unseen_set = set(UNSEEN_TERMS_12)
    seen_set = set(SEEN_TERMS_12)

    # Strictly speaker-disjoint AND term-disjoint partitioning
    train_df = clean_df[
        (clean_df["split"] == "train")
        & (~clean_df["canon_terms"].apply(lambda ts: any(t in unseen_set for t in ts)))
    ].reset_index(drop=True)
    val_seen_df = clean_df[
        (clean_df["split"] == "val")
        & (~clean_df["canon_terms"].apply(lambda ts: any(t in unseen_set for t in ts)))
    ].reset_index(drop=True)
    eval_38_df = clean_df[
        (clean_df["split"].isin(["val", "test"]))
        & (clean_df["canon_terms"].apply(lambda ts: any(t in unseen_set for t in ts)))
    ].reset_index(drop=True)
    eval_18_test_df = eval_38_df[eval_38_df["split"] == "test"].reset_index(drop=True)

    # Hard assertions verifying zero speaker overlap and zero term leakage
    train_spks = set(train_df["speaker_id"])
    eval_spks = set(eval_38_df["speaker_id"])
    val_spks = set(val_seen_df["speaker_id"])
    assert len(train_spks & eval_spks) == 0, "Speaker leakage detected between train and eval!"
    assert len(train_spks & val_spks) == 0, "Speaker leakage detected between train and val_seen!"

    observed_train_terms = sorted({t for ts in train_df["canon_terms"] for t in ts})
    assert len(set(observed_train_terms) & unseen_set) == 0, "Term leakage detected in train!"
    assert set(observed_train_terms) == seen_set, f"Mismatch seen terms: {observed_train_terms}"

    # Cache Whisper-Tiny features for train_685 + ALL val (308) + ALL test (245) for Benchmark A + B reuse
    val_all_wavs = df[df["split"] == "val"]["wav_file"].astype(str).tolist()
    test_all_wavs = df[df["split"] == "test"]["wav_file"].astype(str).tolist()
    target_wavs = sorted(set(train_df["wav_file"].astype(str).tolist() + val_all_wavs + test_all_wavs))

    feats = extract_or_load_q3_features(
        manifest_df=df,
        target_wavs=target_wavs,
        all_24_terms=all_24_terms,
        taxonomy_terms_253=list(tax.canonical_terms),
        wav_dir=wav_dir,
        feat_dir=feat_dir,
        n_frames=args.n_frames,
    )

    wav_to_idx = feats["wav_to_idx"]
    pooled_raw = feats["pooled"]
    frames_raw = feats["frames"]
    embs_24_raw = feats["embs_24"]
    term_to_idx_24 = {t: i for i, t in enumerate(all_24_terms)}
    seen_indices_24 = [term_to_idx_24[t] for t in SEEN_TERMS_12]
    seen_to_local = {t: i for i, t in enumerate(SEEN_TERMS_12)}

    # Expand deduplicated multi-term training pairs (utterance_i, seen_term_k)
    train_pair_wav_idx: List[int] = []
    train_pair_targets: List[int] = []
    train_term_dist = Counter()
    for _, r in train_df.iterrows():
        w_idx = wav_to_idx[str(r["wav_file"])]
        for t in r["canon_terms"]:
            if t in seen_to_local:
                train_pair_wav_idx.append(w_idx)
                train_pair_targets.append(seen_to_local[t])
                train_term_dist[t] += 1

    # Strict train-only z-score standardization (zero leakage from unseen terms or val/test audio)
    uniq_train_widx = sorted(set(train_pair_wav_idx))
    audio_mean = pooled_raw[uniq_train_widx].mean(axis=0, keepdims=True).astype(np.float32)
    audio_std = (pooled_raw[uniq_train_widx].std(axis=0, keepdims=True) + 1e-6).astype(np.float32)
    frame_mean = frames_raw[uniq_train_widx].mean(axis=(0, 1), keepdims=True).astype(np.float32)
    frame_std = (frames_raw[uniq_train_widx].std(axis=(0, 1), keepdims=True) + 1e-6).astype(np.float32)
    text_mean = embs_24_raw[seen_indices_24].mean(axis=0, keepdims=True).astype(np.float32)
    text_std = (embs_24_raw[seen_indices_24].std(axis=0, keepdims=True) + 1e-6).astype(np.float32)
    np.savez_compressed(
        feat_dir / "q3_feature_scaler.npz",
        audio_mean=audio_mean,
        audio_std=audio_std,
        frame_mean=frame_mean,
        frame_std=frame_std,
        text_mean=text_mean,
        text_std=text_std,
    )

    pooled_all = ((pooled_raw - audio_mean) / audio_std).astype(np.float32)
    frames_all = ((frames_raw - frame_mean) / frame_std).astype(np.float32)
    embs_24 = ((embs_24_raw - text_mean) / text_std).astype(np.float32)

    train_audio_pooled = pooled_all[train_pair_wav_idx]
    train_audio_frames = frames_all[train_pair_wav_idx]
    train_targets_t = torch.tensor(train_pair_targets, dtype=torch.long)
    seen_proto_embs = torch.tensor(embs_24[seen_indices_24], dtype=torch.float32)

    # Validation seen accuracy check (no unseen terms, no test speakers)
    val_seen_widx = [wav_to_idx[str(wf)] for wf in val_seen_df["wav_file"]]
    val_seen_pooled = pooled_all[val_seen_widx]
    val_seen_golds = val_seen_df["canon_terms"].tolist()

    # Evaluation tensors
    eval_38_widx = [wav_to_idx[str(wf)] for wf in eval_38_df["wav_file"]]
    eval_38_pooled = pooled_all[eval_38_widx]
    eval_38_frames = frames_all[eval_38_widx]
    eval_38_golds = [[t for t in ts if t in unseen_set] for ts in eval_38_df["canon_terms"]]

    eval_18_widx = [wav_to_idx[str(wf)] for wf in eval_18_test_df["wav_file"]]
    eval_18_pooled = pooled_all[eval_18_widx]
    eval_18_frames = frames_all[eval_18_widx]
    eval_18_golds = [[t for t in ts if t in unseen_set] for ts in eval_18_test_df["canon_terms"]]

    # Reference Baseline: Text-Only Prompt Baseline (T5(prompt_text) cosine with T5(term))
    prompt_to_emb = feats["prompt_to_emb"]
    embs_24_norm = embs_24_raw / np.linalg.norm(embs_24_raw, axis=1, keepdims=True)
    prompt_sims_38 = np.stack(
        [
            (prompt_to_emb[str(pid)] / np.linalg.norm(prompt_to_emb[str(pid)])) @ embs_24_norm.T
            for pid in eval_38_df["prompt_id"]
        ],
        axis=0,
    )
    unseen_cols = [term_to_idx_24[t] for t in UNSEEN_TERMS_12]
    prompt_baseline_38 = {
        "setting_a_all_24_terms": score_ranking_metrics(prompt_sims_38, all_24_terms, eval_38_golds, UNSEEN_TERMS_12),
        "setting_b_12_unseen_only": score_ranking_metrics(
            prompt_sims_38[:, unseen_cols], UNSEEN_TERMS_12, eval_38_golds, UNSEEN_TERMS_12
        ),
    }

    # --------------------------------------------------------------------------
    # (a) E0-ProtoCE (Dual Encoder MLP + Fixed prototype_cross_entropy_loss)
    # --------------------------------------------------------------------------
    print("\n[1/3] Training E0-ProtoCE (prototype_cross_entropy_loss + live logit_scale)...", flush=True)
    torch.manual_seed(args.seed)
    m_proto = AudioTextContrastiveModel(audio_in_dim=384, text_in_dim=512, shared_dim=256)
    ds_proto = TensorDataset(torch.tensor(train_audio_pooled, dtype=torch.float32), train_targets_t)
    loader_proto = DataLoader(ds_proto, batch_size=args.batch_size, shuffle=True)
    opt_proto = torch.optim.AdamW(m_proto.parameters(), lr=args.lr, weight_decay=1e-3)
    sched_proto = torch.optim.lr_scheduler.CosineAnnealingLR(opt_proto, T_max=args.epochs)

    best_proto_val = -1.0
    proto_ckpt = model_dir / "q3_e0_protoce.pt"
    proto_last_loss = 0.0
    for ep in range(1, args.epochs + 1):
        m_proto.train()
        m_proto.text_proj.eval()
        tot_l, nb = 0.0, 0
        for ba, bt in loader_proto:
            opt_proto.zero_grad()
            z_a = m_proto.audio_proj(ba)
            z_p = m_proto.text_proj(seen_proto_embs)
            loss = prototype_cross_entropy_loss(
                z_a, z_p, bt, logit_scale=m_proto.get_logit_scale()
            )
            loss.backward()
            opt_proto.step()
            tot_l += float(loss.item())
            nb += 1
        sched_proto.step()
        proto_last_loss = tot_l / max(1, nb)

        # Monitor seen-term val_seen R@1 (disjoint val speakers, seen terms only)
        m_proto.eval()
        with torch.no_grad():
            zv_a = m_proto.audio_proj(torch.tensor(val_seen_pooled, dtype=torch.float32)).numpy()
            zv_p = m_proto.text_proj(seen_proto_embs).numpy()
        val_r1 = score_ranking_metrics(zv_a @ zv_p.T, SEEN_TERMS_12, val_seen_golds, SEEN_TERMS_12)["R@1"]["micro"]
        if val_r1 >= best_proto_val:
            best_proto_val = val_r1
            torch.save(m_proto.state_dict(), proto_ckpt)
        if ep % 10 == 0 or ep == 1:
            print(f"  Epoch {ep:2d}/{args.epochs} | Loss={proto_last_loss:.4f} | Scale={m_proto.get_logit_scale().item():.2f} | ValSeen R@1={val_r1:.2f}%", flush=True)

    m_proto.load_state_dict(torch.load(proto_ckpt, map_location="cpu"))
    res_proto_38 = evaluate_dual_encoder_split(m_proto, eval_38_pooled, embs_24, all_24_terms, UNSEEN_TERMS_12, eval_38_golds)
    res_proto_18 = evaluate_dual_encoder_split(m_proto, eval_18_pooled, embs_24, all_24_terms, UNSEEN_TERMS_12, eval_18_golds)

    # --------------------------------------------------------------------------
    # (b) E0-HardNeg (HardNeg + ProtoCE + Text Prototype Geometry Regularization)
    # --------------------------------------------------------------------------
    print("\n[2/3] Training E0-HardNeg (hard_negative_prototype_loss + multi-class proto reg)...", flush=True)
    torch.manual_seed(args.seed)
    m_hard = AudioTextContrastiveModel(audio_in_dim=384, text_in_dim=512, shared_dim=256)
    with torch.no_grad():
        init_zp_seen = m_hard.text_proj(seen_proto_embs).detach()
    t5_seen_norm = F.normalize(seen_proto_embs, p=2, dim=-1)
    t5_seen_sim = (t5_seen_norm @ t5_seen_norm.T).detach()

    opt_hard = torch.optim.AdamW(m_hard.parameters(), lr=args.lr, weight_decay=1e-3)
    sched_hard = torch.optim.lr_scheduler.CosineAnnealingLR(opt_hard, T_max=args.epochs)
    best_hard_val = -1.0
    hard_ckpt = model_dir / "q3_e0_hardneg.pt"
    hard_last_loss = 0.0

    for ep in range(1, args.epochs + 1):
        m_hard.train()
        m_hard.text_proj.eval()
        tot_l, nb = 0.0, 0
        for ba, bt in loader_proto:
            opt_hard.zero_grad()
            z_a = m_hard.audio_proj(ba)
            z_p = m_hard.text_proj(seen_proto_embs)
            scale = m_hard.get_logit_scale()
            l_ce = prototype_cross_entropy_loss(z_a, z_p, bt, logit_scale=scale)
            l_hn = hard_negative_prototype_loss(
                z_a,
                z_p,
                bt,
                logit_scale=scale,
                hard_neg_weight=args.hard_neg_weight,
                top_k_hard=args.top_k_hard,
            )
            # Multi-class prototype geometry regularization prevents open-set collapse on unseen terms
            l_geo = F.mse_loss(z_p @ z_p.T, t5_seen_sim) + 0.5 * F.mse_loss(z_p, init_zp_seen)
            loss = 0.5 * l_ce + 0.5 * l_hn + 2.0 * l_geo
            loss.backward()
            opt_hard.step()
            tot_l += float(loss.item())
            nb += 1
        sched_hard.step()
        hard_last_loss = tot_l / max(1, nb)

        m_hard.eval()
        with torch.no_grad():
            zv_a = m_hard.audio_proj(torch.tensor(val_seen_pooled, dtype=torch.float32)).numpy()
            zv_p = m_hard.text_proj(seen_proto_embs).numpy()
        val_r1 = score_ranking_metrics(zv_a @ zv_p.T, SEEN_TERMS_12, val_seen_golds, SEEN_TERMS_12)["R@1"]["micro"]
        if val_r1 >= best_hard_val:
            best_hard_val = val_r1
            torch.save(m_hard.state_dict(), hard_ckpt)
        if ep % 10 == 0 or ep == 1:
            print(f"  Epoch {ep:2d}/{args.epochs} | Loss={hard_last_loss:.4f} | Scale={m_hard.get_logit_scale().item():.2f} | ValSeen R@1={val_r1:.2f}%", flush=True)

    m_hard.load_state_dict(torch.load(hard_ckpt, map_location="cpu"))
    res_hard_38 = evaluate_dual_encoder_split(m_hard, eval_38_pooled, embs_24, all_24_terms, UNSEEN_TERMS_12, eval_38_golds)
    res_hard_18 = evaluate_dual_encoder_split(m_hard, eval_18_pooled, embs_24, all_24_terms, UNSEEN_TERMS_12, eval_18_golds)

    # --------------------------------------------------------------------------
    # (c) CrossAttentionContrastiveModel on Real Whisper-Tiny Frame Sequences
    # --------------------------------------------------------------------------
    print(f"\n[3/3] Training CrossAttentionContrastiveModel on Whisper-Tiny frames {train_audio_frames.shape}...", flush=True)
    torch.manual_seed(args.seed)
    m_ca = CrossAttentionContrastiveModel(audio_in_dim=384, text_in_dim=512, shared_dim=256, num_heads=4)
    with torch.no_grad():
        init_ca_zp = m_ca.encode_terms(seen_proto_embs).detach()

    ds_ca = TensorDataset(torch.tensor(train_audio_frames, dtype=torch.float32), train_targets_t)
    loader_ca = DataLoader(ds_ca, batch_size=args.batch_size, shuffle=True)
    opt_ca = torch.optim.AdamW(m_ca.parameters(), lr=args.lr, weight_decay=1e-3)
    sched_ca = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ca, T_max=args.ca_epochs)

    val_seen_frames = frames_all[val_seen_widx]
    best_ca_val = -1.0
    ca_ckpt = model_dir / "q3_cross_attn.pt"
    ca_last_loss = 0.0

    for ep in range(1, args.ca_epochs + 1):
        m_ca.train()
        m_ca.text_proj.eval()
        tot_l, nb = 0.0, 0
        for bf, bt in loader_ca:
            opt_ca.zero_grad()
            scores = m_ca.score_candidates(bf, seen_proto_embs)
            scale = m_ca.get_logit_scale()
            l_ce = F.cross_entropy(scores * scale, bt)
            l_hn = m_ca.compute_prototype_loss(
                bf, seen_proto_embs, bt, hard_neg_weight=1.5, top_k_hard=2
            )
            z_p = m_ca.encode_terms(seen_proto_embs)
            l_geo = F.mse_loss(z_p @ z_p.T, t5_seen_sim) + 0.5 * F.mse_loss(z_p, init_ca_zp)
            loss = 0.5 * l_ce + 0.5 * l_hn + 2.0 * l_geo
            loss.backward()
            opt_ca.step()
            tot_l += float(loss.item())
            nb += 1
        sched_ca.step()
        ca_last_loss = tot_l / max(1, nb)

        m_ca.eval()
        with torch.no_grad():
            sv = m_ca.score_candidates(torch.tensor(val_seen_frames, dtype=torch.float32), seen_proto_embs).numpy()
        val_r1 = score_ranking_metrics(sv, SEEN_TERMS_12, val_seen_golds, SEEN_TERMS_12)["R@1"]["micro"]
        if val_r1 >= best_ca_val:
            best_ca_val = val_r1
            torch.save(m_ca.state_dict(), ca_ckpt)
        if ep % 5 == 0 or ep == 1:
            print(f"  Epoch {ep:2d}/{args.ca_epochs} | Loss={ca_last_loss:.4f} | Scale={m_ca.get_logit_scale().item():.2f} | ValSeen R@1={val_r1:.2f}%", flush=True)

    m_ca.load_state_dict(torch.load(ca_ckpt, map_location="cpu"))
    res_ca_38 = evaluate_cross_attn_split(m_ca, eval_38_frames, embs_24, all_24_terms, UNSEEN_TERMS_12, eval_38_golds)
    res_ca_18 = evaluate_cross_attn_split(m_ca, eval_18_frames, embs_24, all_24_terms, UNSEEN_TERMS_12, eval_18_golds)

    unseen_occ_counts_38 = Counter(t for ts in eval_38_golds for t in ts)
    unseen_occ_counts_18 = Counter(t for ts in eval_18_golds for t in ts)

    payload = {
        "benchmark": "Q3 Leakage-Free Speaker-Disjoint & Term-Disjoint Contrastive Retrieval",
        "source_dataset": str(manifest_path.name),
        "audit_status_filter": "clean_gold",
        "split_integrity": {
            "speaker_overlap_train_eval": len(train_spks & eval_spks),
            "speaker_overlap_train_val_seen": len(train_spks & val_spks),
            "term_overlap_train_unseen": len(set(observed_train_terms) & unseen_set),
            "train_recordings": int(len(train_df)),
            "train_pairs_dedup": int(len(train_pair_targets)),
            "train_speakers": int(len(train_spks)),
            "val_seen_recordings": int(len(val_seen_df)),
            "val_seen_speakers": int(len(val_spks)),
            "eval_38spk_recordings": int(len(eval_38_df)),
            "eval_38spk_speakers": int(len(eval_spks)),
            "eval_38spk_unseen_occurrences": int(sum(len(g) for g in eval_38_golds)),
            "eval_18spk_test_recordings": int(len(eval_18_test_df)),
            "eval_18spk_test_speakers": int(eval_18_test_df["speaker_id"].nunique()),
            "eval_18spk_unseen_occurrences": int(sum(len(g) for g in eval_18_golds)),
        },
        "terms_partition": {
            "total_unique_terms": 24,
            "seen_train_terms": SEEN_TERMS_12,
            "unseen_heldout_terms": UNSEEN_TERMS_12,
            "train_pair_distribution": dict(sorted(train_term_dist.items())),
            "eval_38spk_unseen_distribution": dict(sorted(unseen_occ_counts_38.items())),
            "eval_18spk_test_unseen_distribution": dict(sorted(unseen_occ_counts_18.items())),
        },
        "training_config": {
            "seed": args.seed,
            "epochs_dual": args.epochs,
            "epochs_cross_attn": args.ca_epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "hard_neg_weight": args.hard_neg_weight,
            "top_k_hard": args.top_k_hard,
            "whisper_encoder": "openai/whisper-tiny (active speech frames)",
            "text_encoder": "google-t5/t5-small",
            "frame_sequence_shape": [args.n_frames, 384],
            "logit_scale_mode": "live_tensor_multiplication_no_detach",
        },
        "eval_38_speakers_val_plus_test": {
            "prompt_text_only_baseline": prompt_baseline_38,
            "E0_ProtoCE": res_proto_38,
            "E0_HardNeg_Reg": res_hard_38,
            "CrossAttentionContrastiveModel": res_ca_38,
        },
        "eval_18_speakers_test_only": {
            "E0_ProtoCE": res_proto_18,
            "E0_HardNeg_Reg": res_hard_18,
            "CrossAttentionContrastiveModel": res_ca_18,
        },
        "checkpoints": {
            "E0_ProtoCE": str(proto_ckpt),
            "E0_HardNeg_Reg": str(hard_ckpt),
            "CrossAttentionContrastiveModel": str(ca_ckpt),
        },
        "final_metrics_summary": {
            "E0_ProtoCE": {
                "val_seen_best_r1": round(best_proto_val, 2),
                "final_logit_scale": round(float(m_proto.get_logit_scale().item()), 3),
                "final_loss": round(proto_last_loss, 4),
            },
            "E0_HardNeg_Reg": {
                "val_seen_best_r1": round(best_hard_val, 2),
                "final_logit_scale": round(float(m_hard.get_logit_scale().item()), 3),
                "final_loss": round(hard_last_loss, 4),
            },
            "CrossAttentionContrastiveModel": {
                "val_seen_best_r1": round(best_ca_val, 2),
                "final_logit_scale": round(float(m_ca.get_logit_scale().item()), 3),
                "final_loss": round(ca_last_loss, 4),
            },
        },
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }

    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 80)
    print("BENCHMARK A SUMMARY (38 UNSEEN SPEAKERS, 12 UNSEEN TERMS)")
    print("=" * 80)
    for name, res in payload["eval_38_speakers_val_plus_test"].items():
        sa = res["setting_a_all_24_terms"]
        sb = res["setting_b_12_unseen_only"]
        print(
            f"{name:32s} | "
            f"SetA(24): R@1={sa['R@1']['micro']:5.2f} R@3={sa['R@3']['micro']:5.2f} R@5={sa['R@5']['micro']:5.2f} MRR={sa['MRR']['micro']:5.2f} | "
            f"SetB(12): R@1={sb['R@1']['micro']:5.2f} R@3={sb['R@3']['micro']:5.2f} R@5={sb['R@5']['micro']:5.2f} MRR={sb['MRR']['micro']:5.2f}"
        )
    print(f"\nSaved Benchmark A results to {out_path}")


if __name__ == "__main__":
    main()
