"""Evaluation probes for the binary model."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import BinaryLM, State


def load_bits(path: str | Path) -> np.ndarray:
    return np.unpackbits(np.fromfile(path, dtype=np.uint8))


@torch.no_grad()
def score_bits(
    model: BinaryLM,
    bits: np.ndarray,
    *,
    batch_lanes: int = 4096,
    window: int = 512,
    device: str | torch.device = "cuda",
    max_bits: int | None = None,
) -> dict:
    """Average next-bit loss/accuracy on a packed validation bit stream."""
    model.eval()
    n = len(bits)
    n = (n // (batch_lanes * window)) * (batch_lanes * window)
    if max_bits is not None:
        n = min(n, (max_bits // (batch_lanes * window)) * (batch_lanes * window))
    if n == 0:
        return {"bits": 0, "bits_per_bit": float("nan"), "accuracy": float("nan")}
    x_np = bits[:n].reshape(batch_lanes, -1)
    lane_len = x_np.shape[1]
    state = model.init_state(batch_lanes, device)
    prev = torch.zeros(batch_lanes, 1, device=device)
    total_loss = 0.0
    correct = 0
    total = 0
    for start in range(0, lane_len, window):
        chunk = torch.from_numpy(x_np[:, start : start + window].copy()).to(device).float()
        x = torch.cat([prev, chunk[:, :-1] * 2 - 1], dim=1)
        logits, state = model(x, state)
        loss = F.binary_cross_entropy_with_logits(logits, chunk, reduction="sum")
        total_loss += float(loss)
        correct += int(((logits >= 0) == chunk.bool()).sum())
        total += chunk.numel()
        prev = chunk[:, -1:] * 2 - 1
        state = state.detach()
    model.train()
    return {
        "bits": total,
        "bits_per_bit": total_loss / max(1, total) / math.log(2),
        "accuracy": correct / max(1, total),
    }


def sample_contexts(
    text: bytes,
    *,
    n: int = 128,
    context_bits: int = 128,
    seed: int = 44,
    mixed_prefix: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return byte-aligned contexts and the following byte."""
    rng = np.random.default_rng(seed)
    ctx_bytes = context_bits // 8
    if len(text) <= ctx_bytes + 1:
        raise ValueError("text is too short for the requested context")
    positions = rng.integers(ctx_bytes, len(text) - 1, size=n)
    contexts = np.stack(
        [np.unpackbits(np.frombuffer(text[p - ctx_bytes : p], dtype=np.uint8)) for p in positions]
    ).astype(np.uint8)
    targets = np.array([text[p] for p in positions], dtype=np.int64)
    if mixed_prefix:
        for row in contexts:
            k = int(rng.integers(0, max(1, context_bits // 2)))
            row[:k] = rng.integers(0, 2, k, dtype=np.uint8)
    return contexts, targets


@torch.no_grad()
def byte_candidate_probe(
    model: BinaryLM,
    contexts: np.ndarray,
    targets: np.ndarray,
    *,
    device: str | torch.device = "cuda",
    batch: int = 8,
    context_chunk: int = 128,
) -> dict:
    """Rank the next byte among all 256 values.

    This mirrors the v0.26/v0.27 probe: the first bit is predicted from the
    state alone, then the remaining seven bits are predicted autoregressively
    for every candidate byte.
    """
    model.eval()
    n = len(contexts)
    if n == 0:
        return {}
    all_bits = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).astype(np.uint8)
    cand = torch.from_numpy(all_bits).to(device)  # (256, 8)
    cand_x = (cand[:, :7].float() * 2 - 1)

    ranks = []
    space_probs = []
    other_probs = []
    for lo in range(0, n, batch):
        hi = min(n, lo + batch)
        ctx = torch.from_numpy(contexts[lo:hi].copy()).to(device).float() * 2 - 1
        _, state = model(ctx, None)
        first = model.state_logits(state)  # (b,)
        b = hi - lo
        state_rep = State(
            state.h.repeat_interleave(256, dim=1),
            state.banks.repeat_interleave(256, dim=1),
        )
        z, _ = model(cand_x.repeat(b, 1), state_rep)  # (b*256, 7)
        logits = torch.cat([first.repeat_interleave(256)[:, None], z], dim=1)
        target_bits = cand.repeat(b, 1).float()
        ll = -F.binary_cross_entropy_with_logits(
            logits, target_bits, reduction="none"
        ).sum(dim=1).reshape(b, 256)
        probs = ll.softmax(dim=1)
        tgt = torch.from_numpy(targets[lo:hi]).to(device)
        tgt_ll = ll.gather(1, tgt[:, None])
        rank = (ll > tgt_ll).sum(dim=1) + 1
        ranks.append(rank.cpu())
        space_probs.append(probs[:, 32].cpu())
        mask = torch.ones(256, dtype=torch.bool, device=device)
        mask[32] = False
        other_probs.append(probs[:, mask].mean(dim=1).cpu())
    ranks = torch.cat(ranks)
    sp = torch.cat(space_probs)
    op = torch.cat(other_probs)
    auc = float(((sp[:, None] > op[None, :]).float() + 0.5 * (sp[:, None] == op[None, :]).float()).mean())
    model.train()
    return {
        "n": int(n),
        "byte_top1": float((ranks == 1).float().mean()),
        "byte_top5": float((ranks <= 5).float().mean()),
        "mean_rank": float(ranks.float().mean()),
        "space_auc": auc,
        "space_mean_probability": float(sp.mean()),
        "other_mean_probability": float(op.mean()),
    }


def evaluate_text(
    model: BinaryLM,
    val_text: bytes,
    *,
    device: str | torch.device = "cuda",
    n_contexts: int = 128,
    context_bits: int = 128,
    seed: int = 44,
) -> dict:
    ctx, tgt = sample_contexts(val_text, n=n_contexts, context_bits=context_bits, seed=seed)
    clean = byte_candidate_probe(model, ctx, tgt, device=device)
    mctx, _ = sample_contexts(
        val_text, n=n_contexts, context_bits=context_bits, seed=seed + 1, mixed_prefix=True
    )
    mixed = byte_candidate_probe(model, mctx, tgt, device=device)
    return {"clean_context": clean, "mixed_context": mixed}
