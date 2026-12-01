"""GPU trainer for the NaNGenesis binary model.

Designed for one RTX PRO 6000 Blackwell (97 GB) and a 10B-bit budget.  The
trainer keeps the model tiny (roughly 11k parameters) and puts all the
parallelism into independent bit-stream lanes.  State is carried across
windows but detached, which is the same truncated-BPTT convention used by the
CPU v0.27 trainer.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .corpus.build import PHASES, PhaseConfig, phases_by_name
from .evaluate import evaluate_text, load_bits, score_bits
from .model import BinaryLM, State, count_parameters


@dataclass
class TrainConfig:
    data_dir: Path = Path("artifacts/corpora")
    raw_dir: Path = Path("artifacts/raw")
    out_dir: Path = Path("artifacts/run")
    device: str = "cuda"
    batch_lanes: int = 6144
    window_bits: int = 512
    grad_accum: int = 1
    lr: float = 1.5e-3
    min_lr: float = 1e-4
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    clip: float = 1.0
    warmup_bits: int = 50_000_000
    phase_warmup_bits: int = 10_000_000
    eval_every_bits: int = 500_000_000
    save_every_bits: int = 500_000_000
    log_every_bits: int = 50_000_000
    max_bits: int | None = None
    scheduler_bits: int | None = None
    seed: int = 1234
    hidden: int = 48
    bank_dim: int = 16
    n_banks: int = 5
    scan_block: int = 32
    gate_l1: float = 0.0
    use_read_gates: bool = False
    use_copy_attention: bool = False
    copy_contextual: bool = False
    copy_ctx_pre: bool = True
    copy_pos_vector: bool = False
    use_shared_address: bool = False
    use_address_router: bool = False
    router_features: int = 4
    copy_offset_corruption: float = 0.0
    copy_offset_max: int = 4
    use_delta_memory: bool = False
    delta_dim: int = 128
    delta_window: int = 12
    delta_gain: float = 0.01
    delta_eta: float = 0.1
    delta_address: str = "linear"
    delta_familiarity: bool = False
    shared_views: str = "h"
    shared_window_bits: str = "12"
    shared_dim: int = 8
    shared_independent_qk: bool = False
    shared_lag: str = "none"
    shared_fourier_k: int = 6
    shared_gate: str = "state"
    shared_layernorm: bool = False
    shared_center: bool = False
    shared_whiten: bool = False
    shared_orth_init: bool = True
    shared_expand_dim: int = 0
    shared_topk: int = 0
    shared_transforms: bool = False
    shared_bank_mode: str = "raw"
    shared_scale_space: bool = False
    shared_scale_combine: str = "router"
    shared_readout: str = "attention"
    shared_window_dropout: float = 0.0
    shared_view_gate: bool = False
    shared_steps: int = 1
    shared_gain: float = 0.0
    fresh_optimizer: bool = False
    carry_state_across_phases: bool = False
    use_phase_geometry: bool = True
    compile: bool = False
    phases: list[str] = field(default_factory=lambda: [p.name for p in PHASES])

    def to_json(self) -> dict:
        d = asdict(self)
        for k in ("data_dir", "raw_dir", "out_dir"):
            d[k] = str(d[k])
        return d


def _build_val_text(raw_dir: Path, out_path: Path, max_bytes: int = 24_000_000) -> Path:
    if out_path.exists() and out_path.stat().st_size >= min(max_bytes, 1_000_000):
        return out_path
    from .corpus.text import iter_documents, normalize_text

    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    tmp = out_path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        for doc in iter_documents(raw_dir, "val"):
            text = normalize_text(doc.get("text", ""))
            if not text:
                continue
            b = text.encode("utf-8", errors="replace") + b"\n\n"
            f.write(b)
            written += len(b)
            if written >= max_bytes:
                break
    if written == 0:
        # Fall back to any available text, so smoke tests still run.
        for doc in iter_documents(raw_dir, None):
            text = normalize_text(doc.get("text", ""))
            if text:
                tmp.write_bytes(text.encode("utf-8", errors="replace"))
                break
    tmp.replace(out_path)
    return out_path


class Trainer:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self.out_dir = Path(cfg.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(cfg.device)
        shared_config = {
            "views": tuple(v.strip() for v in cfg.shared_views.split(",") if v.strip()),
            "window_bits": tuple(
                int(v) for v in cfg.shared_window_bits.split(",") if v.strip()
            ),
            "dim": cfg.shared_dim,
            "independent_qk": cfg.shared_independent_qk,
            "lag": cfg.shared_lag,
            "fourier_k": cfg.shared_fourier_k,
            "gate": cfg.shared_gate,
            "layernorm": cfg.shared_layernorm,
            "center": cfg.shared_center,
            "whiten": cfg.shared_whiten,
            "orth_init": cfg.shared_orth_init,
            "expand_dim": cfg.shared_expand_dim,
            "topk": cfg.shared_topk,
            "transforms": cfg.shared_transforms,
            "bank_mode": cfg.shared_bank_mode,
            "scale_space": cfg.shared_scale_space,
            "scale_combine": cfg.shared_scale_combine,
            "readout": cfg.shared_readout,
            "window_dropout": cfg.shared_window_dropout,
            "view_gate": cfg.shared_view_gate,
            "steps": cfg.shared_steps,
            "residual_gain": cfg.shared_gain,
        }
        self.model = BinaryLM(
            hidden=cfg.hidden,
            bank_dim=cfg.bank_dim,
            n_banks=cfg.n_banks,
            seed=cfg.seed,
            scan_block=cfg.scan_block,
            use_read_gates=cfg.use_read_gates,
            use_copy_attention=cfg.use_copy_attention,
            copy_contextual=cfg.copy_contextual,
            copy_ctx_pre=cfg.copy_ctx_pre,
            copy_pos_vector=cfg.copy_pos_vector,
            use_shared_address=cfg.use_shared_address,
            shared_config=shared_config if cfg.use_shared_address else None,
            use_address_router=cfg.use_address_router,
            router_features=cfg.router_features,
            copy_offset_corruption=cfg.copy_offset_corruption,
            copy_offset_max=cfg.copy_offset_max,
            use_delta_memory=cfg.use_delta_memory,
            delta_config={
                "dim": cfg.delta_dim,
                "window": cfg.delta_window,
                "gain": cfg.delta_gain,
                "eta": cfg.delta_eta,
                "address": cfg.delta_address,
                "familiarity": cfg.delta_familiarity,
            }
            if cfg.use_delta_memory
            else None,
        ).to(self.device)
        self.opt = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.lr,
            betas=(cfg.beta1, cfg.beta2),
            weight_decay=cfg.weight_decay,
        )
        self.report: dict = {
            "config": cfg.to_json(),
            "model": {
                "parameters": count_parameters(self.model),
                "hidden": self.model.hidden,
                "bank_dim": self.model.bank_dim,
                "banks": self.model.n_banks,
            },
            "rows": [],
            "evals": [],
            "phases": [],
        }
        self.bits_seen = 0
        self.updates = 0
        self.inherited_bits = 0
        self.inherited_updates = 0
        self.lifetime_bits = 0
        self.lifetime_updates = 0
        self.wall_start = time.time()
        self.phase_index = 0
        self.window_index = 0
        self.phase_name = ""
        self.batch_lanes = cfg.batch_lanes
        self.window_bits = cfg.window_bits
        self.prev = torch.zeros(self.batch_lanes, 1, device=self.device)
        self.state = self.model.init_state(self.batch_lanes, self.device)
        self._last_log_bits = -10**30
        self._last_eval_bits = 0
        self._last_save_bits = 0
        self._phase_start_bits = 0
        self._window_loss = 0.0
        self._window_count = 0
        self._last_time = time.time()
        self._last_bits = 0
        self._last_grad_norm = 0.0
        self._interrupted = False

    # ------------------------------------------------------------------
    # checkpoint / report
    # ------------------------------------------------------------------
    def _checkpoint(self) -> dict:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.opt.state_dict(),
            "state": self.state,
            "prev": self.prev,
            "bits_seen": self.bits_seen,
            "updates": self.updates,
            "lifetime_bits": self.lifetime_bits,
            "lifetime_updates": self.lifetime_updates,
            "inherited_bits": self.inherited_bits,
            "inherited_updates": self.inherited_updates,
            "batch_lanes": self.batch_lanes,
            "window_bits": self.window_bits,
            "phase_index": self.phase_index,
            "window_index": self.window_index,
            "phase_name": self.phase_name,
            "config": self.cfg.to_json(),
            "shared_config": self.model.shared_config,
            "delta_config": self.model.delta_config,
            "report": self.report,
        }

    def save(self, name: str = "latest.pt") -> None:
        path = self.out_dir / name
        tmp = path.with_suffix(".tmp")
        torch.save(self._checkpoint(), tmp)
        tmp.replace(path)
        (self.out_dir / "report.json").write_text(json.dumps(self.report, indent=2))

    def load_weights(self, path: Path) -> bool:
        """Initialise a new run from a previous checkpoint's weights.

        The old lifetime counter, lane state, and window index are deliberately
        not restored.  This is a new developmental run from inherited weights,
        not a resume of the old phase schedule.
        """
        if not path.exists():
            raise FileNotFoundError(f"init checkpoint not found: {path}")
        ck = torch.load(path, map_location=self.device, weights_only=False)
        has_read_gates = any("read_gate" in k for k in ck.get("model", {}))
        has_copy = any("copy_query" in k for k in ck.get("model", {}))
        has_ctx = any("copy_ctx_key" in k for k in ck.get("model", {}))
        flag = ck.get("model", {}).get("copy_ctx_pre_flag")
        has_pre = bool(flag.item()) if flag is not None else False
        has_pos_vec = any(
            "copy_pos_vec" in k for k in ck.get("model", {})
        )
        has_shared = any(
            k.startswith("shared_head.") for k in ck.get("model", {})
        )
        has_router = any(
            k.startswith("address_router.") for k in ck.get("model", {})
        )
        has_delta = any(
            k.startswith("delta_head.") for k in ck.get("model", {})
        )
        ck_delta_cfg = ck.get("delta_config", {}) or {}
        fam_mismatch = self.cfg.use_delta_memory and (
            bool(self.cfg.delta_familiarity)
            != bool(ck_delta_cfg.get("familiarity", False))
        )
        copy_mode_mismatch = self.cfg.use_copy_attention and (
            not has_copy
            or (self.cfg.copy_contextual != has_ctx)
            or (self.cfg.copy_contextual and self.cfg.copy_ctx_pre != has_pre)
            or (self.cfg.copy_pos_vector != has_pos_vec)
        )
        shared_mismatch = self.cfg.use_shared_address and not has_shared
        router_mismatch = self.cfg.use_address_router and not has_router
        delta_mismatch = self.cfg.use_delta_memory and not has_delta
        new_params = (
            (self.cfg.use_read_gates and not has_read_gates)
            or copy_mode_mismatch
            or shared_mismatch
            or router_mismatch
            or delta_mismatch
            or fam_mismatch
        )
        state_dict = ck["model"]
        if fam_mismatch:
            state_dict = {
                k: v
                for k, v in state_dict.items()
                if not k.startswith("delta_head.gate.")
            }
        self.model.load_state_dict(state_dict, strict=not new_params)
        inherited_bits = int(ck.get("lifetime_bits", ck.get("bits_seen", 0)))
        inherited_updates = int(ck.get("lifetime_updates", ck.get("updates", 0)))
        if new_params or self.cfg.fresh_optimizer:
            print("[train] optimizer state starts fresh", flush=True)
        elif "optimizer" in ck:
            # Do not silently discard the AdamW moments.  A failed load here
            # changes the developmental regime and must be visible.
            self.opt.load_state_dict(ck["optimizer"])
            loaded_steps = [
                int(v["step"])
                for v in self.opt.state.values()
                if isinstance(v, dict) and "step" in v
            ]
            opt_step = max(loaded_steps) if loaded_steps else 0
            # The optimizer step is the ground truth for cumulative updates;
            # older checkpoints may have a reset lifetime counter.
            inherited_updates = max(inherited_updates, opt_step)
            print(
                f"[train] optimizer moments loaded: {len(self.opt.state)} params, "
                f"step={opt_step}",
                flush=True,
            )
        self.inherited_bits = inherited_bits
        self.inherited_updates = inherited_updates
        self.lifetime_bits = inherited_bits
        self.lifetime_updates = inherited_updates
        self.report["init_from"] = str(path)
        self.report["init_bits"] = inherited_bits
        self.report["init_updates"] = inherited_updates
        self.report["init_phase"] = ck.get("phase_name", "")
        print(
            f"[train] initialised from {path} "
            f"({inherited_bits / 1e9:.3f}B inherited bits, "
            f"{inherited_updates:,} inherited updates, "
            f"phase {ck.get('phase_name', '')})",
            flush=True,
        )
        return True

    def load(self, path: Path) -> bool:
        if not path.exists():
            return False
        ck = torch.load(path, map_location=self.device, weights_only=False)
        cfg = ck.get("config", {})
        self.batch_lanes = int(ck.get("batch_lanes", cfg.get("batch_lanes", self.cfg.batch_lanes)))
        self.window_bits = int(ck.get("window_bits", cfg.get("window_bits", self.cfg.window_bits)))
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["optimizer"])
        self.state = ck["state"].to(self.device)
        self.prev = ck["prev"].to(self.device)
        self.bits_seen = int(ck["bits_seen"])
        self.updates = int(ck["updates"])
        self.inherited_bits = int(ck.get("inherited_bits", 0))
        self.inherited_updates = int(ck.get("inherited_updates", 0))
        self.lifetime_bits = int(ck.get("lifetime_bits", self.inherited_bits + self.bits_seen))
        self.lifetime_updates = int(
            ck.get("lifetime_updates", self.inherited_updates + self.updates)
        )
        self.phase_index = int(ck.get("phase_index", 0))
        self.window_index = int(ck.get("window_index", 0))
        self.phase_name = ck.get("phase_name", "")
        self.report = ck.get("report", self.report)
        self._last_log_bits = self.bits_seen
        self._last_eval_bits = self.bits_seen
        self._last_save_bits = self.bits_seen
        self._last_time = time.time()
        self._last_bits = self.bits_seen
        return True

    # ------------------------------------------------------------------
    # schedule
    # ------------------------------------------------------------------
    def _lr(self) -> float:
        cfg = self.cfg
        if cfg.warmup_bits > 0 and self.bits_seen < cfg.warmup_bits:
            base = cfg.lr * (self.bits_seen / max(1, cfg.warmup_bits))
        else:
            # The schedule duration is independent of --max-bits.  A smoke
            # test must not collapse the learning rate after a few windows.
            total = cfg.scheduler_bits or sum(p.bits for p in self._phase_configs())
            progress = min(1.0, max(0.0, self.bits_seen / max(1, total)))
            base = cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * progress))
        # Phase shift: ramp back up over a short window after each boundary.
        since = self.bits_seen - self._phase_start_bits
        if cfg.phase_warmup_bits > 0 and since < cfg.phase_warmup_bits:
            base *= 0.15 + 0.85 * (since / cfg.phase_warmup_bits)
        return max(cfg.min_lr * 0.1, base)

    def _set_lr(self) -> None:
        lr = self._lr()
        for group in self.opt.param_groups:
            group["lr"] = lr

    def _phase_configs(self) -> list[PhaseConfig]:
        table = phases_by_name()
        return [table[n] for n in self.cfg.phases if n in table]

    # ------------------------------------------------------------------
    # data
    # ------------------------------------------------------------------
    def _load_phase(
        self,
        phase: PhaseConfig,
        split: str = "train",
        batch: int | None = None,
        window: int | None = None,
    ) -> np.ndarray | None:
        batch = self.batch_lanes if batch is None else batch
        window = self.window_bits if window is None else window
        path = Path(self.cfg.data_dir) / f"{phase.name}_{split}.bin"
        if not path.exists():
            return None
        bits = load_bits(path)
        step = batch * window
        usable = (len(bits) // step) * step
        if usable == 0:
            return None
        bits = bits[:usable]
        return bits.reshape(batch, -1)

    def _val_bits(self, phase: PhaseConfig) -> np.ndarray | None:
        path = Path(self.cfg.data_dir) / f"{phase.name}_val.bin"
        if path.exists():
            return load_bits(path)
        return None

    # ------------------------------------------------------------------
    # main loop
    # ------------------------------------------------------------------
    def run(self) -> dict:
        cfg = self.cfg
        torch.backends.cudnn.enabled = False
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        val_text_path = _build_val_text(Path(cfg.raw_dir), Path(cfg.out_dir) / "val_text.bin")
        val_text = val_text_path.read_bytes()

        phases = self._phase_configs()
        if not phases:
            raise RuntimeError("no phases selected")
        resume_phase = self.phase_index
        resume_window = self.window_index

        for pi in range(self.phase_index, len(phases)):
            phase = phases[pi]
            path = Path(cfg.data_dir) / f"{phase.name}_train.bin"
            if not path.exists():
                print(f"[train] missing {path}; skipping {phase.name}", flush=True)
                continue
            self.phase_index = pi
            self.phase_name = phase.name
            self._phase_start_bits = self.bits_seen
            if cfg.use_phase_geometry:
                batch = int(phase.batch_lanes or cfg.batch_lanes)
                window = int(phase.window_bits or cfg.window_bits)
            else:
                batch, window = cfg.batch_lanes, cfg.window_bits
            geometry_changed = batch != self.batch_lanes or window != self.window_bits
            if geometry_changed:
                self.batch_lanes, self.window_bits = batch, window
                self.window_index = 0
                resume_window = 0
            data = self._load_phase(phase, "train", batch, window)
            if data is None:
                print(f"[train] {path} too small for B={batch}, T={window}", flush=True)
                continue
            lane_len = data.shape[1]
            n_windows = lane_len // window
            if not cfg.carry_state_across_phases or geometry_changed:
                self.state = self.model.init_state(batch, self.device)
                self.prev = torch.zeros(batch, 1, device=self.device)
                if not geometry_changed:
                    self.window_index = 0
            start_window = resume_window if pi == resume_phase else 0
            print(
                f"[train] phase {pi + 1}/{len(phases)} {phase.name}: "
                f"{lane_len * batch / 1e9:.3f}B bits, "
                f"B={batch} T={window}, {n_windows} windows, "
                f"start_window={start_window}",
                flush=True,
            )
            if not any(p.get("name") == phase.name for p in self.report["phases"]):
                self.report["phases"].append(
                    {
                        "name": phase.name,
                        "bits": int(lane_len * batch),
                        "windows": int(n_windows),
                        "start_bits": self.bits_seen,
                    }
                )
            p0 = time.time()
            for wi in range(start_window, n_windows):
                self.window_index = wi
                start = wi * window
                chunk_np = data[:, start : start + window]
                y = torch.from_numpy(chunk_np.copy()).to(self.device, non_blocking=True).float()
                x = torch.cat([self.prev, y[:, :-1] * 2 - 1], dim=1)
                gate_penalty = torch.tensor(0.0, device=self.device)
                if cfg.gate_l1 > 0:
                    logits, new_state, gate_means = self.model(
                        x, self.state, return_gate_means=True
                    )
                    gate_penalty = cfg.gate_l1 * torch.stack(gate_means).sum()
                    loss = F.binary_cross_entropy_with_logits(logits, y, reduction="mean") + gate_penalty
                else:
                    logits, new_state = self.model(x, self.state)
                    loss = F.binary_cross_entropy_with_logits(logits, y, reduction="mean")
                (loss / cfg.grad_accum).backward()
                self.state = new_state.detach()
                self.prev = y[:, -1:] * 2 - 1
                self.bits_seen += batch * window
                self.lifetime_bits = self.inherited_bits + self.bits_seen
                self._window_loss += float(loss.detach())
                self._window_count += 1
                if (wi + 1) % cfg.grad_accum == 0 or wi == n_windows - 1:
                    gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.clip)
                    self._last_grad_norm = float(gn)
                    self._set_lr()
                    self.opt.step()
                    self.opt.zero_grad(set_to_none=True)
                    self.updates += 1
                    self.lifetime_updates = self.inherited_updates + self.updates
                else:
                    # With gradient accumulation, most logging windows do not
                    # perform an optimizer step.  Report the most recent
                    # measured norm rather than a misleading zero.
                    gn = torch.tensor(self._last_grad_norm)
                # ---- logging ----
                if self.bits_seen - self._last_log_bits >= cfg.log_every_bits or wi == n_windows - 1:
                    now = time.time()
                    dt = max(1e-9, now - self._last_time)
                    dbits = self.bits_seen - self._last_bits
                    mean_loss = self._window_loss / max(1, self._window_count)
                    row = {
                        "phase": phase.name,
                        "phase_index": pi,
                        "window": wi,
                        "batch_lanes": batch,
                        "window_bits": window,
                        "bits": int(self.bits_seen),
                        "lifetime_bits": int(self.inherited_bits + self.bits_seen),
                        "phase_bits": int(self.bits_seen - self._phase_start_bits),
                        "loss_bits_per_bit": mean_loss / math.log(2),
                        "lr": float(self.opt.param_groups[0]["lr"]),
                        "grad_norm": float(gn),
                        "updates": int(self.updates),
                        "lifetime_updates": int(self.inherited_updates + self.updates),
                        "bits_per_second": dbits / dt,
                        "wall_seconds": now - self.wall_start,
                        "gpu_gb": torch.cuda.max_memory_allocated() / 1e9 if self.device.type == "cuda" else 0.0,
                    }
                    self.report["rows"].append(row)
                    print(json.dumps(row), flush=True)
                    self._window_loss = 0.0
                    self._window_count = 0
                    self._last_log_bits = self.bits_seen
                    self._last_time = now
                    self._last_bits = self.bits_seen
                    # ---- eval ----
                    if self.bits_seen - self._last_eval_bits >= cfg.eval_every_bits or wi == n_windows - 1:
                        self.evaluate(phase)
                        self._last_eval_bits = self.bits_seen
                    # ---- checkpoint ----
                    if self.bits_seen - self._last_save_bits >= cfg.save_every_bits or wi == n_windows - 1:
                        self.save("latest.pt")
                        self.save(f"{phase.name}.pt")
                        self._last_save_bits = self.bits_seen
                if cfg.max_bits is not None and self.bits_seen >= cfg.max_bits:
                    self._interrupted = True
                    break
            if self._interrupted:
                break
            # Phase boundary: always evaluate and checkpoint.
            self.evaluate(phase)
            self.save("latest.pt")
            self.save(f"{phase.name}.pt")
            print(
                f"[train] phase {phase.name} done in {time.time() - p0:.1f}s; "
                f"total {self.bits_seen / 1e9:.3f}B bits",
                flush=True,
            )
        self.save("final.pt")
        self.report["final"] = {
            "bits": int(self.bits_seen),
            "updates": int(self.updates),
            "lifetime_bits": int(self.inherited_bits + self.bits_seen),
            "lifetime_updates": int(self.inherited_updates + self.updates),
            "inherited_bits": int(self.inherited_bits),
            "inherited_updates": int(self.inherited_updates),
            "wall_seconds": time.time() - self.wall_start,
            "bits_per_second": self.bits_seen / max(1e-9, time.time() - self.wall_start),
            "parameters": count_parameters(self.model),
        }
        (self.out_dir / "report.json").write_text(json.dumps(self.report, indent=2))
        print(json.dumps(self.report["final"], indent=2), flush=True)
        return self.report

    # ------------------------------------------------------------------
    # evaluation
    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(self, phase: PhaseConfig) -> None:
        cfg = self.cfg
        t0 = time.time()
        ev: dict = {"phase": phase.name, "bits": int(self.bits_seen)}
        try:
            ev["text"] = evaluate_text(
                self.model,
                (Path(cfg.out_dir) / "val_text.bin").read_bytes(),
                device=self.device,
                n_contexts=96,
            )
        except Exception as e:
            ev["text_error"] = f"{type(e).__name__}: {e}"
        vb = self._val_bits(phase)
        if vb is not None:
            try:
                ev["phase_val"] = score_bits(
                    self.model,
                    vb,
                    batch_lanes=min(2048, self.batch_lanes),
                    window=min(512, self.window_bits),
                    device=self.device,
                )
            except Exception as e:
                ev["phase_val_error"] = f"{type(e).__name__}: {e}"
        ev["seconds"] = time.time() - t0
        self.report["evals"].append(ev)
        print(json.dumps({"eval": ev}, default=str), flush=True)
        self.save("latest.pt")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train the binary model on phase corpora.")
    ap.add_argument("--data-dir", type=Path, default=Path("artifacts/corpora"))
    ap.add_argument("--raw-dir", type=Path, default=Path("artifacts/raw"))
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/run"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-lanes", type=int, default=6144)
    ap.add_argument("--window-bits", type=int, default=512)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--warmup-bits", type=int, default=50_000_000)
    ap.add_argument("--phase-warmup-bits", type=int, default=10_000_000)
    ap.add_argument("--eval-every-bits", type=int, default=500_000_000)
    ap.add_argument("--save-every-bits", type=int, default=500_000_000)
    ap.add_argument("--log-every-bits", type=int, default=50_000_000)
    ap.add_argument("--max-bits", type=int, default=None)
    ap.add_argument("--scheduler-bits", type=int, default=None,
                    help="override the LR schedule duration (default: total phase bits)")
    ap.add_argument("--phases", default="all")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--scan-block", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=48)
    ap.add_argument("--bank-dim", type=int, default=16)
    ap.add_argument("--n-banks", type=int, default=5)
    ap.add_argument("--gate-l1", type=float, default=0.0)
    ap.add_argument("--read-gates", action="store_true")
    ap.add_argument("--copy-attention", action="store_true")
    ap.add_argument("--copy-contextual", action="store_true")
    ap.add_argument("--copy-contextual-post", action="store_true")
    ap.add_argument("--copy-pos-vector", action="store_true")
    ap.add_argument("--shared-address", action="store_true")
    ap.add_argument("--address-router", action="store_true")
    ap.add_argument("--router-features", type=int, default=4)
    ap.add_argument("--copy-offset-corruption", type=float, default=0.0)
    ap.add_argument("--copy-offset-max", type=int, default=4)
    ap.add_argument("--delta-memory", action="store_true")
    ap.add_argument("--delta-dim", type=int, default=128)
    ap.add_argument("--delta-window", type=int, default=12)
    ap.add_argument("--delta-gain", type=float, default=0.01)
    ap.add_argument("--delta-eta", type=float, default=0.1)
    ap.add_argument("--delta-address", default="linear", choices=["linear", "codebook"])
    ap.add_argument("--delta-familiarity", action="store_true")
    ap.add_argument("--shared-views", default="h",
                    help="comma list: h,window,banks,innovation")
    ap.add_argument("--shared-window-bits", default="12",
                    help="comma list of window widths for the window view")
    ap.add_argument("--shared-dim", type=int, default=8)
    ap.add_argument("--shared-independent-qk", action="store_true")
    ap.add_argument("--shared-lag", default="none", choices=["none", "fourier", "scalar"])
    ap.add_argument("--shared-fourier-k", type=int, default=6)
    ap.add_argument("--shared-gate", default="state", choices=["state", "confidence"])
    ap.add_argument("--shared-layernorm", action="store_true")
    ap.add_argument("--shared-center", action="store_true")
    ap.add_argument("--shared-whiten", action="store_true")
    ap.add_argument("--shared-no-orth-init", action="store_true")
    ap.add_argument("--shared-expand-dim", type=int, default=0)
    ap.add_argument("--shared-topk", type=int, default=0)
    ap.add_argument("--shared-transforms", action="store_true")
    ap.add_argument("--shared-bank-mode", default="raw", choices=["raw", "per_bank", "diff"])
    ap.add_argument("--shared-scale-space", action="store_true")
    ap.add_argument("--shared-scale-combine", default="router", choices=["router", "max"])
    ap.add_argument("--shared-readout", default="attention", choices=["attention", "quadratic"])
    ap.add_argument("--shared-window-dropout", type=float, default=0.0)
    ap.add_argument("--shared-view-gate", action="store_true")
    ap.add_argument("--shared-steps", type=int, default=1)
    ap.add_argument("--shared-gain", type=float, default=0.0)
    ap.add_argument("--fresh-optimizer", action="store_true")
    ap.add_argument("--carry-state", action="store_true")
    ap.add_argument("--no-phase-geometry", action="store_true", help="use one global B/T for every phase")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init-from", type=Path, default=None, help="new run from inherited weights")
    args = ap.parse_args(argv)

    names = [p.name for p in PHASES] if args.phases == "all" else [n.strip() for n in args.phases.split(",")]
    cfg = TrainConfig(
        data_dir=args.data_dir,
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        device=args.device,
        batch_lanes=args.batch_lanes,
        window_bits=args.window_bits,
        grad_accum=args.grad_accum,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_bits=args.warmup_bits,
        phase_warmup_bits=args.phase_warmup_bits,
        eval_every_bits=args.eval_every_bits,
        save_every_bits=args.save_every_bits,
        log_every_bits=args.log_every_bits,
        max_bits=args.max_bits,
        scheduler_bits=args.scheduler_bits,
        seed=args.seed,
        hidden=args.hidden,
        bank_dim=args.bank_dim,
        n_banks=args.n_banks,
        scan_block=args.scan_block,
        gate_l1=args.gate_l1,
        use_read_gates=args.read_gates,
        use_copy_attention=args.copy_attention or args.copy_contextual,
        copy_contextual=args.copy_contextual,
        copy_ctx_pre=not args.copy_contextual_post,
        copy_pos_vector=args.copy_pos_vector,
        use_shared_address=args.shared_address,
        use_address_router=args.address_router,
        router_features=args.router_features,
        copy_offset_corruption=args.copy_offset_corruption,
        copy_offset_max=args.copy_offset_max,
        use_delta_memory=args.delta_memory,
        delta_dim=args.delta_dim,
        delta_window=args.delta_window,
        delta_gain=args.delta_gain,
        delta_eta=args.delta_eta,
        delta_address=args.delta_address,
        delta_familiarity=args.delta_familiarity,
        shared_views=args.shared_views,
        shared_window_bits=args.shared_window_bits,
        shared_dim=args.shared_dim,
        shared_independent_qk=args.shared_independent_qk,
        shared_lag=args.shared_lag,
        shared_fourier_k=args.shared_fourier_k,
        shared_gate=args.shared_gate,
        shared_layernorm=args.shared_layernorm,
        shared_center=args.shared_center,
        shared_whiten=args.shared_whiten,
        shared_orth_init=not args.shared_no_orth_init,
        shared_expand_dim=args.shared_expand_dim,
        shared_topk=args.shared_topk,
        shared_transforms=args.shared_transforms,
        shared_bank_mode=args.shared_bank_mode,
        shared_scale_space=args.shared_scale_space,
        shared_scale_combine=args.shared_scale_combine,
        shared_readout=args.shared_readout,
        shared_window_dropout=args.shared_window_dropout,
        shared_view_gate=args.shared_view_gate,
        shared_steps=args.shared_steps,
        shared_gain=args.shared_gain,
        fresh_optimizer=args.fresh_optimizer,
        carry_state_across_phases=args.carry_state,
        use_phase_geometry=not args.no_phase_geometry,
        compile=args.compile,
        phases=names,
    )
    trainer = Trainer(cfg)
    if args.init_from is not None:
        if args.resume:
            raise SystemExit("--resume and --init-from are mutually exclusive")
        trainer.load_weights(args.init_from)
    if args.resume:
        if trainer.load(Path(args.out_dir) / "latest.pt"):
            print(f"[train] resumed at {trainer.bits_seen / 1e9:.4f}B bits, phase {trainer.phase_name}", flush=True)
    try:
        trainer.run()
    except KeyboardInterrupt:
        print("[train] interrupted; saving checkpoint", flush=True)
        trainer.save("interrupted.pt")
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
