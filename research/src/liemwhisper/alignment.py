"""Small reusable shared-space contrastive loss component.

This module does not implement a complete encoder or experiment.
"""
from __future__ import annotations

import math
from typing import Optional, Union

import torch
from torch import Tensor
from torch.nn import functional as F


def _resolve_logit_scale(
    temperature: Union[float, Tensor] = 0.07,
    logit_scale: Optional[Union[float, Tensor]] = None,
) -> Union[float, Tensor]:
    """Resolve multiplicative logit scale without detaching live tensor parameters.

    If ``logit_scale`` is provided, validate positivity and use it directly.
    Otherwise, ``temperature <= 1.0`` is treated as standard softmax temperature
    ``tau`` (``scale = 1 / tau``), whereas ``temperature > 1.0`` is treated as an
    inverse-temperature ``exp(log_scale)`` value so legacy callers never divide
    logits by ``14.286``.
    """
    if logit_scale is not None:
        if isinstance(logit_scale, Tensor):
            if torch.any(logit_scale <= 0):
                raise ValueError("logit_scale must be positive")
            return logit_scale
        val = float(logit_scale)
        if val <= 0:
            raise ValueError("logit_scale must be positive")
        return val

    if isinstance(temperature, Tensor):
        if torch.any(temperature <= 0):
            raise ValueError("temperature must be positive")
        return torch.where(temperature <= 1.0, 1.0 / temperature, temperature)

    temp_val = float(temperature)
    if temp_val <= 0:
        raise ValueError("temperature must be positive")
    return (1.0 / temp_val) if temp_val <= 1.0 else temp_val


def symmetric_info_nce(
    audio_embeddings: Tensor,
    text_embeddings: Tensor,
    temperature: Union[float, Tensor] = 0.07,
    logit_scale: Optional[Union[float, Tensor]] = None,
) -> Tensor:
    """Symmetric CLIP-style InfoNCE for UNIQUE positive terms per batch.

    Repeated identical target terms require prototype/multi-positive handling
    (see ``prototype_cross_entropy_loss`` and ``hard_negative_prototype_loss``).
    Both inputs have shape ``[batch, embedding_dimension]``.
    """
    if audio_embeddings.ndim != 2 or audio_embeddings.shape != text_embeddings.shape:
        raise ValueError("Both embedding batches must have identical [B, D] shape")
    if audio_embeddings.shape[0] < 2:
        raise ValueError("Batch must contain at least two distinct pairs")
    scale = _resolve_logit_scale(temperature=temperature, logit_scale=logit_scale)
    audio = F.normalize(audio_embeddings, p=2, dim=-1)
    text = F.normalize(text_embeddings, p=2, dim=-1)
    logits = (audio @ text.T) * scale
    targets = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))


def retrieval_topk(audio_embeddings: Tensor, text_embeddings: Tensor, k: int = 5) -> Tensor:
    """Return zero-based Top-K lexical candidate indices using cosine similarity."""
    if audio_embeddings.ndim != 2 or text_embeddings.ndim != 2 or audio_embeddings.shape[1] != text_embeddings.shape[1]:
        raise ValueError("Expected [N,D] audio and [M,D] text embeddings with shared D")
    if not 1 <= k <= text_embeddings.shape[0]:
        raise ValueError("k must be within candidate count")
    scores = F.normalize(audio_embeddings, dim=-1) @ F.normalize(text_embeddings, dim=-1).T
    return scores.topk(k, dim=1).indices


def prototype_cross_entropy_loss(
    audio_emb: Tensor,
    proto_emb: Tensor,
    targets: Tensor,
    logit_scale: Union[float, Tensor] = 1.0 / 0.07,
) -> Tensor:
    """Prototype-based audio-to-text cross-entropy over K unique term prototypes.

    Unlike in-batch symmetric InfoNCE, comparing audio embeddings ``[B, D]``
    against unique class prototypes ``[K, D]`` avoids false-negative collisions
    whenever a batch contains repeated classes (e.g., ``batch_size=32`` over
    ``K=18`` training terms).
    """
    if audio_emb.ndim != 2 or proto_emb.ndim != 2:
        raise ValueError("Expected 2D tensors [B, D] and [K, D]")
    if audio_emb.shape[1] != proto_emb.shape[1]:
        raise ValueError("Embedding dimensions must match")
    if targets.ndim != 1 or targets.shape[0] != audio_emb.shape[0]:
        raise ValueError("targets must have shape [B]")
    scale = _resolve_logit_scale(logit_scale=logit_scale)
    audio = F.normalize(audio_emb, p=2, dim=-1)
    protos = F.normalize(proto_emb, p=2, dim=-1)
    logits = (audio @ protos.T) * scale
    return F.cross_entropy(logits, targets)


def hard_negative_prototype_loss(
    audio_embeddings: Tensor,
    prototype_embeddings: Tensor,
    targets: Tensor,
    temperature: Union[float, Tensor] = 0.07,
    hard_neg_weight: float = 2.0,
    top_k_hard: int = 3,
    logit_scale: Optional[Union[float, Tensor]] = None,
) -> Tensor:
    """Prototype-based contrastive InfoNCE with explicit hard-negative margin emphasis.

    Unlike in-batch InfoNCE, comparing audio embeddings directly against unique class
    prototypes eliminates false-negative collisions when multiple batch items share a term.
    For each sample, the top-k highest-scoring incorrect prototypes receive an additive
    log-margin boost before softmax, concentrating gradients on confusable distractors.
    """
    if audio_embeddings.ndim != 2 or prototype_embeddings.ndim != 2:
        raise ValueError("Expected 2D tensors [B, D] and [K, D]")
    if audio_embeddings.shape[1] != prototype_embeddings.shape[1]:
        raise ValueError("Embedding dimensions must match")
    if targets.ndim != 1 or targets.shape[0] != audio_embeddings.shape[0]:
        raise ValueError("targets must have shape [B]")
    if hard_neg_weight < 1.0:
        raise ValueError("hard_neg_weight must be >= 1.0")

    scale = _resolve_logit_scale(temperature=temperature, logit_scale=logit_scale)
    audio = F.normalize(audio_embeddings, p=2, dim=-1)
    protos = F.normalize(prototype_embeddings, p=2, dim=-1)
    logits = (audio @ protos.T) * scale  # [B, K]

    num_classes = protos.shape[0]
    k_hard = min(max(0, top_k_hard), max(0, num_classes - 1))
    if k_hard > 0 and hard_neg_weight > 1.0:
        # Mask out ground-truth targets before mining top-k hard negative distractors
        target_mask = F.one_hot(targets, num_classes=num_classes).bool()
        neg_logits = logits.masked_fill(target_mask, float("-inf"))
        _, hard_indices = torch.topk(neg_logits, k=k_hard, dim=1)
        boost_mask = torch.zeros_like(logits)
        boost_mask.scatter_(1, hard_indices, math.log(hard_neg_weight))
        logits = logits + boost_mask

    return F.cross_entropy(logits, targets)
