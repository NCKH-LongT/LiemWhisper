"""
LiemWhisper Open-Vocabulary Terminology Recognition: Audio-Text Contrastive Learning
====================================================================================
Implements zero-shot / unseen technical term retrieval via joint Audio-Text representation:
1. Audio Encoder (Whisper acoustic features) + Text Encoder (Multilingual Sentence-BERT).
2. Symmetric InfoNCE Contrastive Loss to project both modalities into a shared d=256 embedding space.
3. Disjoint Train/Test term partitioning (Zero Leakage: T_train ∩ T_test = ∅).
4. FAISS Cosine Similarity retrieval for evaluating Unseen Term Recognition.

Research Question:
    Can LiemWhisper improve the recognition of specialized terms NOT present in training
    data compared to vanilla Whisper / PhoWhisper baselines?
"""

import os
import sys
import json
import math
import time
from typing import List, Dict, Any, Tuple, Optional

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import faiss

# Import contrastive losses from alignment module
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

try:
    from .alignment import (
        symmetric_info_nce,
        prototype_cross_entropy_loss,
        hard_negative_prototype_loss,
    )
except (ImportError, ValueError):
    from alignment import (
        symmetric_info_nce,
        prototype_cross_entropy_loss,
        hard_negative_prototype_loss,
    )


# Canonical list of 6 Unseen Test Terms (Disjoint from 18 Train Terms)
UNSEEN_TEST_TERMS = [
    "Load Testing",
    "Stress Testing",
    "Code Coverage",
    "Statement Coverage",
    "Bug Report",
    "Equivalence Partitioning"
]


def partition_dataset_by_terms(
    df: pd.DataFrame,
    unseen_terms: List[str] = UNSEEN_TEST_TERMS
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    """
    Partitions dataset into Train and Unseen-Test sets by disjoint terms.
    Ensures that NO audio in the Train set contains ANY of the Unseen Test Terms.
    """
    unseen_set = set(t.lower() for t in unseen_terms)
    train_rows = []
    test_rows = []

    for idx, r in df.iterrows():
        raw_gt = str(r.get("gold_terms", ""))
        terms = [t.strip().lower() for t in raw_gt.split(";") if t.strip()]

        # If any term is in the unseen set, this utterance is strictly for test
        is_unseen = any(t in unseen_set for t in terms)
        if is_unseen:
            test_rows.append(r)
        else:
            train_rows.append(r)

    train_df = pd.DataFrame(train_rows).reset_index(drop=True)
    test_df = pd.DataFrame(test_rows).reset_index(drop=True)

    # Collect actual unique terms in each split
    train_terms = sorted(list(set(
        t.strip().title()
        for raw in train_df["gold_terms"].dropna()
        for t in str(raw).split(";") if t.strip()
    )))
    test_terms = sorted(list(set(
        t.strip().title()
        for raw in test_df["gold_terms"].dropna()
        for t in str(raw).split(";") if t.strip() and t.strip().lower() in unseen_set
    )))

    # Verify zero leakage
    leakage = set(t.lower() for t in train_terms).intersection(set(t.lower() for t in test_terms))
    assert len(leakage) == 0, f"Critical Data Leakage detected: {leakage}"

    return train_df, test_df, train_terms, test_terms


class AudioProjectionHead(nn.Module):
    """Projects Whisper acoustic features to shared embedding space."""
    def __init__(self, in_features: int = 384, shared_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, shared_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return F.normalize(out, p=2, dim=-1)


class TextProjectionHead(nn.Module):
    """Projects Multilingual Text Encoder embeddings to shared embedding space."""
    def __init__(self, in_features: int = 512, shared_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, shared_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return F.normalize(out, p=2, dim=-1)


class AudioTextContrastiveModel(nn.Module):
    """
    Joint Audio-Text Dual-Encoder Model.
    Learns shared space where audio of a term is close to the text of the term.
    """
    def __init__(
        self,
        audio_in_dim: int = 384,
        text_in_dim: int = 512,
        shared_dim: int = 256,
        *,
        audio_dim: Optional[int] = None,
        text_dim: Optional[int] = None,
        proj_dim: Optional[int] = None,
    ):
        super().__init__()
        resolved_audio = audio_in_dim if audio_dim is None else audio_dim
        resolved_text = text_in_dim if text_dim is None else text_dim
        resolved_proj = shared_dim if proj_dim is None else proj_dim
        self.audio_dim = resolved_audio
        self.text_dim = resolved_text
        self.proj_dim = resolved_proj
        self.audio_proj = AudioProjectionHead(resolved_audio, resolved_proj)
        self.text_proj = TextProjectionHead(resolved_text, resolved_proj)
        self.temperature = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def get_logit_scale(self) -> torch.Tensor:
        """Return differentiable positive logit scale clamped to CLIP upper bound."""
        return self.temperature.exp().clamp(min=1e-4, max=100.0)

    def forward(self, audio_feat: torch.Tensor, text_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_audio = self.audio_proj(audio_feat)
        z_text = self.text_proj(text_feat)
        return z_audio, z_text

    def compute_loss(
        self,
        z_audio: torch.Tensor,
        z_text: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logit_scale = self.get_logit_scale()
        if targets is not None:
            return prototype_cross_entropy_loss(z_audio, z_text, targets, logit_scale=logit_scale)
        return symmetric_info_nce(z_audio, z_text, logit_scale=logit_scale)

    def compute_prototype_loss(
        self,
        audio_feat: torch.Tensor,
        proto_text_feat: torch.Tensor,
        targets: torch.Tensor,
        hard_neg_weight: float = 1.0,
        top_k_hard: int = 0,
    ) -> torch.Tensor:
        """Compute prototype cross-entropy (with optional hard-negative boost) over K unique classes."""
        z_audio = self.audio_proj(audio_feat)
        z_proto = self.text_proj(proto_text_feat)
        logit_scale = self.get_logit_scale()
        if hard_neg_weight > 1.0 and top_k_hard > 0:
            return hard_negative_prototype_loss(
                z_audio,
                z_proto,
                targets,
                logit_scale=logit_scale,
                hard_neg_weight=hard_neg_weight,
                top_k_hard=top_k_hard,
            )
        return prototype_cross_entropy_loss(z_audio, z_proto, targets, logit_scale=logit_scale)


class CrossAttentionContrastiveModel(nn.Module):
    """
    Text-Conditioned Multi-Head Cross-Attention Contrastive Model.
    Instead of diluting rare technical terms via global whole-utterance mean pooling,
    each candidate glossary prototype z_t_k queries the frame-level acoustic sequence
    H_a [B, T, d_a] to attend specifically to the acoustic frames carrying that term.
    Supports both 3D frame sequences [B, T, audio_in_dim] and 2D pooled vectors [B, audio_in_dim].
    """

    def __init__(
        self,
        audio_in_dim: int = 384,
        text_in_dim: int = 512,
        shared_dim: int = 256,
        num_heads: int = 4,
    ):
        super().__init__()
        if shared_dim % num_heads != 0:
            raise ValueError("shared_dim must be divisible by num_heads")
        self.shared_dim = shared_dim
        self.num_heads = num_heads
        self.head_dim = shared_dim // num_heads

        self.audio_proj = AudioProjectionHead(audio_in_dim, shared_dim)
        self.text_proj = TextProjectionHead(text_in_dim, shared_dim)
        self.q_proj = nn.Linear(shared_dim, shared_dim)
        self.k_proj = nn.Linear(shared_dim, shared_dim)
        self.v_proj = nn.Linear(shared_dim, shared_dim)
        self.out_proj = nn.Linear(shared_dim, shared_dim)
        self.temperature = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def get_logit_scale(self) -> torch.Tensor:
        """Return differentiable positive logit scale clamped to CLIP upper bound."""
        return self.temperature.exp().clamp(min=1e-4, max=100.0)

    def encode_frames(self, audio_feat: torch.Tensor) -> torch.Tensor:
        """Accepts [B, T, D_a] or [B, D_a] and returns normalized [B, T, shared_dim]."""
        if audio_feat.ndim == 2:
            audio_feat = audio_feat.unsqueeze(1)
        bsz, seq_len, feat_dim = audio_feat.shape
        flat = self.audio_proj(audio_feat.reshape(bsz * seq_len, feat_dim))
        return flat.reshape(bsz, seq_len, self.shared_dim)

    def encode_terms(self, text_feat: torch.Tensor) -> torch.Tensor:
        """Accepts [K, D_t] and returns L2-normalized [K, shared_dim]."""
        return self.text_proj(text_feat)

    def forward(
        self,
        audio_frames: torch.Tensor,
        term_embs: torch.Tensor,
        frame_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute term-conditioned similarity scores of shape [B, K]."""
        return self.score_candidates(audio_frames, term_embs, frame_mask=frame_mask)

    def score_candidates(
        self,
        audio_frames: torch.Tensor,
        term_embs: torch.Tensor,
        frame_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Computes term-conditioned cosine similarity matrix of shape [B, K].
        frame_mask: optional boolean tensor [B, T] where True indicates valid frames.
        """
        z_frames = self.encode_frames(audio_frames)  # [B, T, D]
        z_terms = self.encode_terms(term_embs)       # [K, D]
        bsz, seq_len, _ = z_frames.shape
        num_terms = z_terms.shape[0]

        # Multi-head projections: Q [K, H, d_h], K_a & V_a [B, T, H, d_h]
        q = self.q_proj(z_terms).view(num_terms, self.num_heads, self.head_dim)
        k_a = self.k_proj(z_frames).view(bsz, seq_len, self.num_heads, self.head_dim)
        v_a = self.v_proj(z_frames).view(bsz, seq_len, self.num_heads, self.head_dim)

        # Attention weights: [B, K, H, T]
        attn_logits = torch.einsum("khd,bthd->bkht", q, k_a) / math.sqrt(self.head_dim)
        if frame_mask is not None:
            mask_bool = frame_mask.bool()
            mask_exp = mask_bool.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T]
            all_masked = ~mask_exp.any(dim=-1, keepdim=True)
            safe_logits = attn_logits.masked_fill(~mask_exp & ~all_masked, float("-inf"))
            attn_weights = F.softmax(safe_logits, dim=-1)
            attn_weights = attn_weights.masked_fill(all_masked, 0.0)
            mask_f = mask_bool.unsqueeze(-1).to(z_frames.dtype)  # [B, T, 1]
            z_frames_mean = (z_frames * mask_f).sum(dim=1, keepdim=True) / mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        else:
            attn_weights = F.softmax(attn_logits, dim=-1)
            z_frames_mean = z_frames.mean(dim=1, keepdim=True)

        # Term-conditioned pooled audio vectors: [B, K, H, d_h] -> [B, K, D]
        pooled = torch.einsum("bkht,bthd->bkhd", attn_weights, v_a).reshape(bsz, num_terms, self.shared_dim)
        z_audio_cond = F.normalize(self.out_proj(pooled) + z_frames_mean, p=2, dim=-1)
        z_terms_norm = F.normalize(z_terms, p=2, dim=-1).unsqueeze(0)  # [1, K, D]
        return (z_audio_cond * z_terms_norm).sum(dim=-1)  # [B, K]

    def compute_prototype_loss(
        self,
        audio_frames: torch.Tensor,
        term_embs: torch.Tensor,
        targets: torch.Tensor,
        frame_mask: Optional[torch.Tensor] = None,
        hard_neg_weight: float = 2.0,
        top_k_hard: int = 3,
    ) -> torch.Tensor:
        if hard_neg_weight < 1.0:
            raise ValueError("hard_neg_weight must be >= 1.0")
        scores = self.score_candidates(audio_frames, term_embs, frame_mask=frame_mask)
        logit_scale = self.get_logit_scale()
        logits = scores * logit_scale
        num_classes = term_embs.shape[0]
        k_hard = min(max(0, top_k_hard), max(0, num_classes - 1))
        if k_hard > 0 and hard_neg_weight > 1.0:
            target_mask = F.one_hot(targets, num_classes=num_classes).bool()
            neg_logits = logits.masked_fill(target_mask, float("-inf"))
            _, hard_idx = torch.topk(neg_logits, k=k_hard, dim=1)
            boost = torch.zeros_like(logits)
            boost.scatter_(1, hard_idx, math.log(hard_neg_weight))
            logits = logits + boost
        return F.cross_entropy(logits, targets)


class FaissTermRetriever:
    """
    FAISS-based Cosine Similarity Index for fast retrieval over candidate terms.
    Used during inference to retrieve the closest term given an audio embedding.
    """
    def __init__(self, candidate_terms: List[str], text_embeddings: np.ndarray):
        self.candidate_terms = candidate_terms
        dim = text_embeddings.shape[1]

        # Inner Product with normalized vectors == Cosine Similarity
        self.index = faiss.IndexFlatIP(dim)
        norm_embeddings = text_embeddings / np.linalg.norm(text_embeddings, axis=1, keepdims=True)
        self.index.add(norm_embeddings.astype(np.float32))

    def retrieve(self, query_audio_emb: np.ndarray, k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieves Top-K candidate terms for a given query audio embedding.
        """
        if query_audio_emb.ndim == 1:
            query_audio_emb = query_audio_emb.reshape(1, -1)
        norm_q = query_audio_emb / np.linalg.norm(query_audio_emb, axis=1, keepdims=True)
        scores, indices = self.index.search(norm_q.astype(np.float32), k)

        results = []
        for rank in range(k):
            idx = indices[0][rank]
            if 0 <= idx < len(self.candidate_terms):
                results.append({
                    "rank": rank + 1,
                    "term": self.candidate_terms[idx],
                    "similarity": float(scores[0][rank])
                })
        return results
