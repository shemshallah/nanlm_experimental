"""Train OctoField SSCF-100M: nine warm-started dense recurrent field experts
on frozen canonical lexical embeddings.

Train-only protocol:
  * training bytes come from ``wiki.train.raw`` excluding the canonical
    calibration span [17,500,000, 17,508,192) and excluding the fixed
    train-only holdout (last ``--holdout-bytes`` bytes);
  * checkpoint selection uses only fixed holdout raw byte BPB;
  * evaluation panels are never read here.  A separate final evaluation step,
    run only after selection, scores the unified panels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from binarylm.sscf_field100m import (
    DenseFieldExpert,
    build_warm_experts,
    expert_total_param_count,
    extract_frozen_embeddings,
)
from binarylm.sscf_unified import HashContextStream50M_v3, HybridExpert

CAL_LO = 17_500_000
CAL_HI = 17_508_192


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def make_holdout(raw, nbytes=2_000_000, seg_len=2048, nseg=4):
    n = len(raw)
    holdout_start = max(0, n - nbytes)
    usable = max(0, n - holdout_start - seg_len)
    segs = []
    for k in range(nseg):
        off = holdout_start + (usable * k // max(1, nseg - 1) if nseg > 1 else 0)
        segs.append(np.asarray(raw[off:off + seg_len], dtype=np.uint8).copy())
    return holdout_start, segs


def sample_train_batch(raw, rng, batch, seq, train_end):
    starts = rng.integers(0, max(1, train_end - seq - 1), size=batch)
    bad = (starts < CAL_HI) & (starts + seq + 1 > CAL_LO)
    while bad.any():
        starts[bad] = rng.integers(0, max(1, train_end - seq - 1), size=int(bad.sum()))
        bad = (starts < CAL_HI) & (starts + seq + 1 > CAL_LO)
    return np.stack([np.asarray(raw[s:s + seq + 1], dtype=np.uint8) for s in starts])


def load_wiki_experts(source_unified, device):
    ck = torch.load(source_unified, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or ck.get("format") != "sscf-unified-v1":
        raise ValueError("source unified checkpoint must be canonical sscf-unified-v1")
    w = ck["weights"]
    wcfg = ck.get("config", {}).get("wiki_adapter", {})
    shared = HybridExpert(hidden=int(wcfg.get("hidden", 128)), kernel=int(wcfg.get("kernel", 5)))
    delta = HybridExpert(hidden=int(wcfg.get("hidden", 128)), kernel=int(wcfg.get("kernel", 5)))
    shared.load_state_dict(w["wiki_shared"], strict=True)
    delta.load_state_dict(w["wiki_delta_wiki"], strict=True)
    shared = shared.to(device).eval()
    delta = delta.to(device).eval()
    for p in list(shared.parameters()) + list(delta.parameters()):
        p.requires_grad_(False)
    return shared, delta


@torch.no_grad()
def build_holdout_cache(base, segs, device):
    cache = []
    for seg in segs:
        T = len(seg)
        x = torch.from_numpy(seg.astype(np.int64))[None].to(device)
        inp = extract_frozen_embeddings(base, x[:, :-1])
        targets = x[0, 1:].contiguous()
        cache.append((inp, targets, T))
    return cache


@torch.no_grad()
def eval_holdout(experts, wiki_shared, wiki_delta, cache, device, use_autocast=True):
    for e in experts:
        e.eval()
    wiki_shared.eval()
    wiki_delta.eval()
    K = len(experts)
    per_expert = [[] for _ in range(K)]
    ens_geom = []
    ens_prob = []
    for inp, targets, T in cache:
        lps = []
        probs = []
        for i, exp in enumerate(experts):
            if use_autocast:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits, hf, _ = exp(inp)
                    logits = logits + wiki_shared(hf) + wiki_delta(hf)
            else:
                logits, hf, _ = exp(inp)
                logits = logits + wiki_shared(hf) + wiki_delta(hf)
            logits = logits[0].float()
            lp = F.log_softmax(logits, dim=-1)
            nll_nats = float(F.nll_loss(lp, targets, reduction="sum").item())
            per_expert[i].append((8.0 + nll_nats / math.log(2.0)) / T)
            lps.append(lp)
            probs.append(torch.exp(lp))
        lp_avg = torch.stack(lps, 0).mean(0)
        nll = float(F.nll_loss(lp_avg, targets, reduction="sum").item())
        ens_geom.append((8.0 + nll / math.log(2.0)) / T)
        p_avg = torch.stack(probs, 0).mean(0).clamp_min(1e-12)
        nll_p = float(-torch.log(p_avg.gather(1, targets[:, None]).squeeze(1)).sum().item())
        ens_prob.append((8.0 + nll_p / math.log(2.0)) / T)
    per_expert_mean = [float(np.mean(v)) for v in per_expert]
    return {
        "per_expert_raw_bpb": per_expert_mean,
        "mean_expert_raw_bpb": float(np.mean(per_expert_mean)),
        "ensemble_geom_raw_bpb": float(np.mean(ens_geom)),
        "ensemble_prob_raw_bpb": float(np.mean(ens_prob)),
    }


def save_experts(path, experts, config, step, elapsed, metrics):
    state = {
        "format": "sscf-field100m-experts-v1",
        "config": config,
        "step": int(step),
        "elapsed": float(elapsed),
        "metrics": metrics,
        "expert_states": [
            {k: v.detach().cpu().clone() for k, v in e.state_dict().items()} for e in experts
        ],
    }
    torch.save(state, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--base-ckpt", required=True)
    ap.add_argument("--source-unified", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--experts", type=int, default=9)
    ap.add_argument("--mode", choices=("partition", "all"), default="partition")
    ap.add_argument("--seconds", type=float, default=900.0)
    ap.add_argument("--batch", type=int, default=72)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr-frac", type=float, default=0.05)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--init-noise", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=131)
    ap.add_argument("--eval-seconds", type=float, default=120.0)
    ap.add_argument("--holdout-bytes", type=int, default=2_000_000)
    ap.add_argument("--no-autocast", action="store_true")
    ap.add_argument("--resume", default="")
    a = ap.parse_args()

    if a.mode == "partition" and a.batch % a.experts != 0:
        raise ValueError("--batch must be divisible by --experts in partition mode")

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and (not a.no_autocast)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base = HashContextStream50M_v3(chunk=64).to(device)
    bck = torch.load(a.base_ckpt, map_location="cpu", weights_only=False)
    bsd = bck["weights"] if isinstance(bck, dict) and "weights" in bck else bck
    base.load_state_dict(bsd, strict=True)
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)
    base_params = sum(p.numel() for p in base.parameters())

    wiki_shared, wiki_delta = load_wiki_experts(a.source_unified, device)
    experts = build_warm_experts(
        base, experts=a.experts, init_noise=a.init_noise, seed=a.seed, chunk=64
    ).to(device)
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        states = ck.get("expert_states", [])
        if len(states) != a.experts:
            raise ValueError(f"resume has {len(states)} experts, expected {a.experts}")
        for exp, sd in zip(experts, states):
            exp.load_state_dict(sd, strict=True)
        print("RESUME_LOADED", a.resume, flush=True)

    expert_params = expert_total_param_count(experts)
    wiki_params = sum(p.numel() for p in list(wiki_shared.parameters()) + list(wiki_delta.parameters()))
    base_total = base_params + wiki_params
    total_params = base_total + expert_params
    print("BASE_PARAMS", base_params, "WIKI_PARAMS", wiki_params,
          "EXPERT_PARAMS_EACH", experts[0].param_count(), "EXPERT_PARAMS_TOTAL", expert_params,
          "TOTAL_UNIFIED_PARAMS", total_params, flush=True)
    print("CONFIG", json.dumps({
        "experts": a.experts, "mode": a.mode, "batch": a.batch, "seq": a.seq,
        "lr": a.lr, "seconds": a.seconds, "init_noise": a.init_noise,
        "weight_decay": a.weight_decay, "seed": a.seed, "seq_len": a.seq,
    }), flush=True)

    raw = np.memmap(a.train, mode="r", dtype=np.uint8)
    holdout_start, holdout_segs = make_holdout(raw, a.holdout_bytes)
    train_end = holdout_start
    cache = build_holdout_cache(base, holdout_segs, device)
    metrics0 = eval_holdout(experts, wiki_shared, wiki_delta, cache, device, use_autocast=use_amp)
    print("START_HOLDOUT", json.dumps(metrics0), flush=True)

    opt = torch.optim.AdamW(experts.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    scaler = None
    if use_amp:
        try:
            scaler = torch.amp.GradScaler("cuda", init_scale=16384.0)
        except TypeError:
            scaler = torch.cuda.amp.GradScaler(init_scale=16384.0)

    best_path = out_dir / "field100m_experts.best.pt"
    last_path = out_dir / "field100m_experts.last.pt"
    save_experts(best_path, experts, vars(a), 0, 0.0, metrics0)
    save_experts(last_path, experts, vars(a), 0, 0.0, metrics0)
    best_metric = metrics0["ensemble_geom_raw_bpb"]
    best_step = 0
    best_metrics = metrics0

    rng = np.random.default_rng(a.seed)
    t0 = time.monotonic()
    last_eval = t0
    step = 0
    skipped = 0
    records = []
    while time.monotonic() - t0 < a.seconds:
        experts.train()
        # The frozen wiki experts are evaluated in train mode so cuDNN allows
        # backward through their GRU to the field hidden states.  They contain
        # no dropout/batch-norm and require_grad is False, so this is identical
        # to eval mode for their forward function.
        wiki_shared.train()
        wiki_delta.train()
        x_np = sample_train_batch(raw, rng, a.batch, a.seq, train_end)
        x = torch.from_numpy(x_np.astype(np.int64)).to(device)
        xin = x[:, :-1]
        y = x[:, 1:]
        inp = extract_frozen_embeddings(base, xin)
        opt.zero_grad(set_to_none=True)
        if a.mode == "partition":
            splits = list(torch.tensor_split(torch.arange(a.batch), a.experts))
            sub_inps = [inp[idx.to(device)] for idx in splits]
            sub_targets = [y[idx.to(device)] for idx in splits]
            active = list(range(a.experts))
        else:
            sub_inps = [inp] * a.experts
            sub_targets = [y] * a.experts
            active = list(range(a.experts))

        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                losses = []
                for ei in active:
                    logits, hf, _ = experts[ei](sub_inps[ei])
                    logits = logits + wiki_shared(hf) + wiki_delta(hf)
                    losses.append(F.cross_entropy(logits.float().reshape(-1, 256),
                                                  sub_targets[ei].reshape(-1)))
                loss = torch.stack(losses).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(experts.parameters(), a.grad_clip, error_if_nonfinite=False)
            if bool(torch.isfinite(gn)):
                scaler.step(opt)
            else:
                opt.zero_grad(set_to_none=True)
                skipped += 1
            scaler.update()
        else:
            losses = []
            for ei in active:
                logits, hf, _ = experts[ei](sub_inps[ei])
                logits = logits + wiki_shared(hf) + wiki_delta(hf)
                losses.append(F.cross_entropy(logits.reshape(-1, 256), sub_targets[ei].reshape(-1)))
            loss = torch.stack(losses).mean()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(experts.parameters(), a.grad_clip, error_if_nonfinite=False)
            if bool(torch.isfinite(gn)):
                opt.step()
            else:
                opt.zero_grad(set_to_none=True)
                skipped += 1

        step += 1
        elapsed = time.monotonic() - t0
        prog = min(elapsed / max(a.seconds, 1e-9), 1.0)
        lr_t = a.lr * (a.min_lr_frac + (1.0 - a.min_lr_frac) * 0.5 * (1.0 + math.cos(math.pi * prog)))
        lr_t *= min(1.0, max(0.05, step / max(1, a.warmup_steps)))
        for pg in opt.param_groups:
            pg["lr"] = lr_t
        if step % 10 == 0:
            ce_bpb = float(loss.detach()) / math.log(2.0)
            print(f"STEP {step} loss {float(loss.detach()):.4f} ce_bpb {ce_bpb:.4f} "
                  f"lr {lr_t:.2e} skipped {skipped} elapsed {elapsed:.1f}", flush=True)
        now = time.monotonic()
        if now - last_eval >= a.eval_seconds or elapsed >= a.seconds:
            last_eval = now
            met = eval_holdout(experts, wiki_shared, wiki_delta, cache, device, use_autocast=use_amp)
            row = {"step": step, "elapsed": time.monotonic() - t0, **met}
            records.append(row)
            print("HOLDOUT_EVAL", json.dumps(row), flush=True)
            save_experts(last_path, experts, vars(a), step, time.monotonic() - t0, met)
            if met["ensemble_geom_raw_bpb"] < best_metric:
                best_metric = met["ensemble_geom_raw_bpb"]
                best_step = step
                best_metrics = met
                save_experts(best_path, experts, vars(a), step, time.monotonic() - t0, met)
                print("BEST_SAVED", str(best_path), round(best_metric, 6), flush=True)
            experts.train()

    # Reload best and evaluate final holdout once more.
    bstate = torch.load(best_path, map_location="cpu", weights_only=False)
    for exp, sd in zip(experts, bstate["expert_states"]):
        exp.load_state_dict(sd, strict=True)
    final_metrics = eval_holdout(experts, wiki_shared, wiki_delta, cache, device, use_autocast=use_amp)
    print("FINAL_HOLDOUT", json.dumps(final_metrics), flush=True)
    report = {
        "status": "FIELD100M_TRAIN_DONE",
        "architecture": "frozen canonical 50M lexical embeddings+wiki experts + warm-started dense recurrent field experts",
        "total_unified_params": total_params,
        "base_params": base_params,
        "wiki_params": wiki_params,
        "expert_params_each": experts[0].param_count(),
        "expert_params_total": expert_params,
        "config": {k: v for k, v in vars(a).items() if k not in ("resume",)},
        "steps": step,
        "skipped_nonfinite": skipped,
        "train_seconds": time.monotonic() - t0,
        "holdout_start": int(holdout_start),
        "holdout_bytes": int(a.holdout_bytes),
        "calibration_excluded": [CAL_LO, CAL_HI],
        "base_checkpoint_sha256": sha256_file(a.base_ckpt),
        "source_unified_sha256": sha256_file(a.source_unified),
        "start_metrics": metrics0,
        "final_metrics": final_metrics,
        "best_step": int(best_step),
        "best_metrics": best_metrics,
        "records": records,
        "best_checkpoint": str(best_path),
    }
    (out_dir / "field100m_train_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("FIELD100M_REPORT", out_dir / "field100m_train_report.json", flush=True)


if __name__ == "__main__":
    main()
