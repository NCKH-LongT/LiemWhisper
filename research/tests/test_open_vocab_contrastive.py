"""
Unit Test Suite for Open-Vocabulary Audio-Text Contrastive Learning & FAISS Retrieval
=====================================================================================
Validates:
1. Zero-leakage disjoint term split (Train terms ∩ Unseen Test terms = ∅).
2. Dual-Encoder projection heads & Symmetric InfoNCE loss computation.
3. FAISS index construction, cosine search, and retrieval consistency.
"""

import os
import sys
import pytest
import torch
import numpy as np
import pandas as pd

src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from liemwhisper.alignment import (
    hard_negative_prototype_loss,
    prototype_cross_entropy_loss,
    symmetric_info_nce,
)
from liemwhisper.open_vocab_contrastive import (
    UNSEEN_TEST_TERMS,
    partition_dataset_by_terms,
    AudioTextContrastiveModel,
    CrossAttentionContrastiveModel,
    FaissTermRetriever
)


def test_disjoint_term_partitioning():
    """Validates that partitioning produces disjoint sets with zero term leakage."""
    csv_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "Data", "gold_with_asr_v1.csv"))
    if not os.path.exists(csv_path):
        pytest.skip("Dataset file not available")

    df = pd.read_csv(csv_path)
    train_df, test_df, train_terms, test_terms = partition_dataset_by_terms(df, UNSEEN_TEST_TERMS)

    assert len(train_df) > 0
    assert len(test_df) > 0
    assert len(test_terms) > 0
    assert len(train_terms) > 0

    # Ensure intersection is completely empty
    train_set = set(t.lower() for t in train_terms)
    test_set = set(t.lower() for t in test_terms)
    intersection = train_set.intersection(test_set)
    assert len(intersection) == 0, f"Found leaked terms: {intersection}"


def test_contrastive_model_forward_and_loss():
    """Validates projection heads and InfoNCE loss gradient flow."""
    model = AudioTextContrastiveModel(audio_in_dim=64, text_in_dim=32, shared_dim=16)

    audio_feat = torch.randn(4, 64)
    text_feat = torch.randn(4, 32)

    z_audio, z_text = model(audio_feat, text_feat)
    assert z_audio.shape == (4, 16)
    assert z_text.shape == (4, 16)

    # Check L2 normalization
    norms_a = torch.norm(z_audio, p=2, dim=-1)
    norms_t = torch.norm(z_text, p=2, dim=-1)
    assert torch.allclose(norms_a, torch.ones_like(norms_a), atol=1e-5)
    assert torch.allclose(norms_t, torch.ones_like(norms_t), atol=1e-5)

    loss = model.compute_loss(z_audio, z_text)
    assert torch.isfinite(loss)
    assert loss.item() > 0.0

    loss.backward()
    assert model.audio_proj.net[0].weight.grad is not None


def test_faiss_retriever_exact_match():
    """Validates FAISS cosine similarity retrieval on candidate terms."""
    terms = ["Load Testing", "Stress Testing", "Code Coverage", "Bug Report"]
    dim = 16

    # Generate distinct normalized embeddings
    np.random.seed(42)
    embs = np.random.randn(len(terms), dim).astype(np.float32)
    embs = embs / np.linalg.norm(embs, axis=1, keepdims=True)

    retriever = FaissTermRetriever(terms, embs)

    # Query with the exact embedding of "Stress Testing" (idx=1)
    query = embs[1]
    res = retriever.retrieve(query, k=2)

    assert len(res) == 2
    assert res[0]["rank"] == 1
    assert res[0]["term"] == "Stress Testing"
    assert pytest.approx(res[0]["similarity"], abs=1e-4) == 1.0


def test_hard_negative_prototype_loss_and_cross_attention():
    """Validates hard-negative prototype loss and CrossAttentionContrastiveModel on 3D & 2D inputs."""
    torch.manual_seed(42)
    audio = torch.randn(6, 16, requires_grad=True)
    protos = torch.randn(8, 16)
    targets = torch.tensor([0, 1, 2, 0, 3, 4], dtype=torch.long)

    loss_plain = hard_negative_prototype_loss(audio, protos, targets, hard_neg_weight=1.0, top_k_hard=0)
    loss_hard = hard_negative_prototype_loss(audio, protos, targets, hard_neg_weight=3.0, top_k_hard=3)
    assert torch.isfinite(loss_hard)
    assert loss_hard.item() > loss_plain.item()
    loss_hard.backward()
    assert audio.grad is not None and torch.isfinite(audio.grad).all()

    # CrossAttentionContrastiveModel on 3D frame sequences with padding mask
    ca_model = CrossAttentionContrastiveModel(audio_in_dim=32, text_in_dim=24, shared_dim=16, num_heads=4)
    frames_3d = torch.randn(3, 10, 32)
    mask = torch.ones(3, 10, dtype=torch.bool)
    mask[:, 7:] = False
    cand_embs = torch.randn(5, 24)
    scores_3d = ca_model.score_candidates(frames_3d, cand_embs, frame_mask=mask)
    assert scores_3d.shape == (3, 5)
    assert torch.all((scores_3d <= 1.0001) & (scores_3d >= -1.0001))

    # Backward compatibility with 2D pooled features
    feats_2d = torch.randn(3, 32)
    scores_2d = ca_model.score_candidates(feats_2d, cand_embs)
    assert scores_2d.shape == (3, 5)

    ca_targets = torch.tensor([0, 2, 4], dtype=torch.long)
    ca_loss = ca_model.compute_prototype_loss(frames_3d, cand_embs, ca_targets, frame_mask=mask)
    assert torch.isfinite(ca_loss)
    ca_loss.backward()
    assert ca_model.q_proj.weight.grad is not None


def test_contrastive_defaults_live_logit_scale_and_no_inverse_temp_division():
    """Verifies (384, 512, 256) defaults, live temperature gradients, and multiplicative scaling."""
    default_model = AudioTextContrastiveModel()
    assert default_model.audio_proj.net[0].in_features == 384
    assert default_model.text_proj.net[0].in_features == 512
    assert default_model.audio_proj.net[-1].out_features == 256

    kw_model = AudioTextContrastiveModel(audio_dim=48, text_dim=24, proj_dim=12)
    assert kw_model.audio_proj.net[0].in_features == 48
    assert kw_model.text_proj.net[0].in_features == 24
    assert kw_model.audio_proj.net[-1].out_features == 12

    torch.manual_seed(7)
    a = torch.randn(4, 12, requires_grad=True)
    t = torch.randn(4, 12, requires_grad=True)
    loss_tau = symmetric_info_nce(a, t, temperature=0.07)
    loss_inv = symmetric_info_nce(a, t, temperature=1.0 / 0.07)
    loss_scale = symmetric_info_nce(a, t, logit_scale=1.0 / 0.07)
    assert torch.allclose(loss_tau, loss_inv, atol=1e-5)
    assert torch.allclose(loss_tau, loss_scale, atol=1e-5)

    z_a, z_t = kw_model(torch.randn(4, 48), torch.randn(4, 24))
    m_loss = kw_model.compute_loss(z_a, z_t)
    m_loss.backward()
    assert kw_model.temperature.grad is not None and torch.isfinite(kw_model.temperature.grad)


def test_prototype_cross_entropy_repeated_classes_and_cross_attention_training():
    """Validates prototype CE on batch_size=32 over K=18 classes and CrossAttention training convergence."""
    torch.manual_seed(11)
    K, D, B = 18, 16, 32
    protos = torch.randn(K, D, requires_grad=True)
    targets = torch.arange(B, dtype=torch.long) % K
    audio = (protos.detach()[targets] + 0.05 * torch.randn(B, D)).requires_grad_(True)
    log_scale = torch.tensor(np.log(1.0 / 0.07), dtype=torch.float32, requires_grad=True)

    loss = prototype_cross_entropy_loss(audio, protos, targets, logit_scale=log_scale.exp().clamp(max=100.0))
    assert torch.isfinite(loss)
    loss.backward()
    assert audio.grad is not None
    assert protos.grad is not None
    assert log_scale.grad is not None

    # Dual-encoder prototype loss method with repeated classes
    dual = AudioTextContrastiveModel(audio_in_dim=24, text_in_dim=20, shared_dim=16)
    p_feats = torch.randn(K, 20)
    a_feats = torch.randn(B, 24)
    p_loss = dual.compute_prototype_loss(a_feats, p_feats, targets)
    assert torch.isfinite(p_loss)
    p_loss.backward()
    assert dual.temperature.grad is not None

    # CrossAttentionContrastiveModel training + all-masked safety check
    ca = CrossAttentionContrastiveModel(audio_in_dim=24, text_in_dim=20, shared_dim=16, num_heads=4)
    class_prototypes = torch.randn(6, 20)
    ca_targets = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1], dtype=torch.long)
    frames = torch.randn(8, 6, 24)
    for idx, t_idx in enumerate(ca_targets):
        frames[idx, 2:4, :20] = class_prototypes[t_idx] * 1.5
    mask = torch.ones(8, 6, dtype=torch.bool)
    mask[:, 5:] = False

    opt = torch.optim.AdamW(ca.parameters(), lr=5e-3)
    losses = []
    for _ in range(15):
        opt.zero_grad()
        l_val = ca.compute_prototype_loss(frames, class_prototypes, ca_targets, frame_mask=mask)
        l_val.backward()
        opt.step()
        losses.append(float(l_val.item()))

    assert losses[-1] < losses[0], f"Expected CrossAttention loss to decrease, got {losses[0]:.4f} -> {losses[-1]:.4f}"
    assert ca.temperature.grad is not None

    # All-False mask edge case must remain finite (no softmax NaN)
    edge_mask = torch.ones(2, 6, dtype=torch.bool)
    edge_mask[1, :] = False
    edge_scores = ca(frames[:2], class_prototypes, frame_mask=edge_mask)
    assert edge_scores.shape == (2, 6)
    assert torch.isfinite(edge_scores).all()

