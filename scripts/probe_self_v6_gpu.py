#!/usr/bin/env python3
"""GPU probe for v6.1 self-extension: synthetic learning check + realistic-shape step timing."""
from __future__ import annotations
import argparse, json, math, time
import torch
import torch.nn.functional as F
from binarylm.sscf_self_v6 import SelfExtension, hardness_weights, self_training_loss


def make_data(seed, n_seq=16, T=32, E=4, device="cpu"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    y = (torch.rand(n_seq, T, 8, generator=g) > 0.5).float()
    good = torch.arange(n_seq) % E
    eb = torch.randn(n_seq, E, T, 8, generator=g)
    sign = 2.0 * y - 1.0
    for b in range(n_seq):
        eb[b, int(good[b])] = 2.2 * sign[b] + 0.6 * torch.randn(T, 8, generator=g)
    router = 0.15 * eb.mean(dim=1) + 0.15 * torch.randn(n_seq, T, 8, generator=g)
    return router.to(device), eb.to(device), y.to(device)


def bpb(out, y):
    return float((F.binary_cross_entropy_with_logits(out, y).item() / math.log(2.0)) * 8.0)


def freeze_legacy(ext):
    for nm in ["expert_encoder", "expert_attn", "v2_core", "v2_h", "v2_direct", "memory2", "v2_mem_mod"]:
        for p in getattr(ext, nm).parameters():
            p.requires_grad_(False)


def train_mode(mode, steps, lr, seed, T, device, d_self=64, B=8):
    torch.manual_seed(seed)
    ext = SelfExtension({"d_self": d_self, "memory_slots": 8, "memory2_slots": 8,
                         "expert_embed_dim": 16, "max_experts": 8}).to(device)
    if mode == "legacy":
        freeze_legacy(ext)
    ext.train()
    opt = torch.optim.AdamW([p for p in ext.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    tr = make_data(101, n_seq=24, T=T, E=4, device=device)
    va = make_data(202, n_seq=24, T=T, E=4, device=device)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    t0 = time.monotonic()
    for step in range(steps):
        idx = torch.randint(0, tr[0].shape[0], (B,), generator=rng).to(device)
        rb, eb, yb = tr[0][idx], tr[1][idx], tr[2][idx]
        out, info = ext.forward_bits(rb, eb, yb, use_persistent=False)
        sw = hardness_weights(rb, yb)
        loss, parts = self_training_loss(out, rb, yb, info, aux_weight=0.02,
                                         anchor_weight=0.005, sample_weights=sw)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(ext.parameters(), 1.0); opt.step()
        if device == "cuda" and step % 20 == 19:
            print(f"  [{mode}] step {step+1}/{steps} loss {float(loss.detach()):.4f} gate {float(ext.self_gate.detach()):.4f} sec {time.monotonic()-t0:.1f}", flush=True)
    elapsed = time.monotonic() - t0
    ext.eval()
    with torch.no_grad():
        out, _ = ext.forward_bits(va[0], va[1], va[2], use_persistent=False)
        val = bpb(out, va[2])
    return {"bpb": val, "gate": float(ext.self_gate.detach()), "sec": elapsed, "sec_per_step": elapsed / max(1, steps)}


def throughput_probe(device, B=4, T=256, E=10, steps=3, d_self=64):
    torch.manual_seed(77)
    ext = SelfExtension({"d_self": d_self, "memory_slots": 16, "memory2_slots": 16,
                         "expert_embed_dim": 16, "max_experts": 16}).to(device)
    ext.train()
    opt = torch.optim.AdamW(ext.parameters(), lr=1e-3)
    rb = torch.randn(B, T, 8, device=device)
    eb = torch.randn(B, E, T, 8, device=device)
    yb = (torch.rand(B, T, 8, device=device) > 0.5).float()
    t0 = time.monotonic()
    for _ in range(steps):
        out, info = ext.forward_bits(rb, eb, yb, use_persistent=False)
        loss, _ = self_training_loss(out, rb, yb, info, aux_weight=0.02, anchor_weight=0.01)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    if device == "cuda": torch.cuda.synchronize()
    elapsed = time.monotonic() - t0
    mem = float(torch.cuda.max_memory_allocated() / 1e9) if device == "cuda" else 0.0
    return {"B": B, "T": T, "E": E, "steps": steps, "sec_per_step": elapsed / steps,
            "gpu_peak_gb": mem}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--T", type=int, default=48)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=9)
    ap.add_argument("--probe-shape", action="store_true")
    a = ap.parse_args()
    print("DEVICE", a.device, torch.cuda.get_device_name(0) if a.device == "cuda" else "", flush=True)
    va = make_data(202, n_seq=24, T=a.T, E=4, device=a.device)
    base = bpb(va[0], va[2])
    leg = train_mode("legacy", a.steps, a.lr, a.seed, a.T, a.device)
    full = train_mode("full", a.steps, a.lr, a.seed, a.T, a.device)
    report = {"status": "SELF_V6_GPU_PROBE", "device": a.device, "steps": a.steps, "T": a.T,
              "router_bpb": base, "legacy": leg, "full_v61": full,
              "full_gain_vs_router": base - full["bpb"],
              "full_gain_vs_legacy": leg["bpb"] - full["bpb"]}
    if a.probe_shape:
        report["shape_probe"] = throughput_probe(a.device)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
