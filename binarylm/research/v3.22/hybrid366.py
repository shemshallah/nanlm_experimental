"""366-compatible hybrid runner: one entry point for the consol366c lineage.

Loads and fully verifies consol366c.pt (fingerprint + embedded metadata),
reconstructs the original 1.4457032448 incumbent hybrid exactly as gpu377
(trunk, primes, dictionaries, calibrators, legacy Transport365 + trained
Fusion, v3.74/v3.75 symbiotic layers, v3.77 stateful and v3.78 residual
sidecars), then attaches the parallel repaired-transport view without
changing any incumbent Fusion input, and fits v3.79 as an outer
zero-initialized sidecar anchored on the v3.78 law. Calibration uses the
strict fixed cutoff in filtered-index coordinates (before_start = cal-span
start, compensated against the scanner's advancing byte clock); panel
evaluation uses the parallel view with all training bytes historical.
The incumbent is the control: its panels, generation, Fusion fingerprint
and trunk fingerprint are re-verified after the candidate runs.
"""
import argparse
import hashlib
import json
import math
import resource
import time
from pathlib import Path

import numpy as np
import torch

from gpu377 import HybridMulti, acquire_prime
from consolidated353 import ConsolidatedField
from evaluate349 import load_interface
from evaluate358 import TRAIN, LENGTH, evidence_hash, load_span
from evaluate361 import LEGACY_TRAIN, EXPECTED
from evaluate362 import calibration_data, fit, span, dict_hash, CAL_OFFSET, CAL_BITS
from evaluate363 import evaluate
from promoted363 import dictionaries, DICTIONARY_HASHES
from robust367 import RobustEvidence, operator_check as robust_check
from symbiotic370 import SymbioticPredictor, collect_calibration as collect_symbiotic370, fit_symbiotic, operator_check as symbiotic370_check
from symbiotic371 import RobustSymbioticPredictor, operator_check as symbiotic371_check
from symbiotic377 import StatefulSymbioticPredictor, collect_calibration as collect_stateful, fit_stateful, operator_check as symbiotic_check
from symbiotic378 import ResidualTransportPredictor, collect_residual_calibration, fit_residual, operator_check as residual_check
from symbiotic379 import ShellSymbioticFusion, ShellSymbioticPredictor, collect_shell_calibration, fit_shell_fusion, operator_check as shell_check
from symbiotic380 import SignedShellPredictor, fit_signed_shell, operator_check as signed_shell_check
from symbiotic381 import MultiViewPredictor, collect_multiview_calibration, fit_multiview, multiview_oracle_diagnostics, operator_check as multiview_check
from symbiotic382 import RelationalPredictor, fit_relational, pairwise_oracle_diagnostics, operator_check as relational_check
from transport365 import Transport, Integrated, collect, fit as fit_transport, BASE, self_test as transport_check, HybridParallelDisjointTransportView
from train343 import PARENT, WIKI_VALID
from train337_wide import rawbits
from train342_native import verify as native_verify, sha
from continue339 import fingerprint
from multi361 import MultiTransfer, operator_check as router_check
from large362 import operator_check

EXPECTED_WEIGHTS = "79475b605b0c2b3e07833d020fe930dfd6b4f584a903d9a3e9a059c5998e5e91"
EXPECTED_PARENT = "d71d1c17c851799ad94120b3c19cdc9b25dd86ece9fe2d88a65b33d4ef22ef03"
INCUMBENT_TRANSPORT365_WIKI_CLEAN = 1.445703244768083


def clone_state(s):
    if torch.is_tensor(s):return s.detach().clone()
    if isinstance(s,tuple):return tuple(clone_state(v) for v in s)
    if isinstance(s,list):return [clone_state(v) for v in s]
    if isinstance(s,dict):return {k:clone_state(v) for k,v in s.items()}
    return s


def state_equal(a,b):
    if torch.is_tensor(a) and torch.is_tensor(b):
        return a.shape==b.shape and torch.equal(a,b)
    if isinstance(a,np.ndarray) and isinstance(b,np.ndarray):
        return a.shape==b.shape and np.array_equal(a,b)
    if isinstance(a,(tuple,list)) and isinstance(b,type(a)):
        return len(a)==len(b) and all(state_equal(x,y) for x,y in zip(a,b))
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys()==b.keys() and all(state_equal(a[k],b[k]) for k in a)
    return a==b


def adapted_parent366(a):
    """consol366-compatible parent loader (gpu377 adapted_parent lineage)."""
    parent=ConsolidatedField(a.scale)
    q=torch.load(a.parent,map_location="cpu",weights_only=True)
    metadata=q.get("metadata",{}) if isinstance(q,dict) else {}
    saved_scale=metadata.get("scale",q.get("scale") if isinstance(q,dict) else None)
    assert saved_scale==a.scale,("checkpoint scale mismatch",saved_scale,a.scale)
    assert metadata.get("version") in ("3.56","3.66-gated-distill") and (metadata.get("mode")==a.lineage or metadata.get("mode")=="consolidation-gated"),("checkpoint lineage mismatch",metadata.get("version"),metadata.get("mode"),a.lineage)
    assert metadata.get("train_sha256")==TRAIN,("checkpoint training corpus mismatch",metadata.get("train_sha256"))
    weights=None
    for key in ("weights","state_dict","model_state_dict","trunk_state_dict","model","trunk"):
        value=q.get(key) if isinstance(q,dict) else None
        if isinstance(value,dict) and value:
            weights=value
            break
    if weights is None and isinstance(q,dict) and q and all(torch.is_tensor(v) for v in q.values()):
        weights=q
    assert weights is not None,"checkpoint does not expose a recognizable native state dict"
    if any(k.startswith("module.") for k in weights):
        weights={k.removeprefix("module."):v for k,v in weights.items()}
    if any(k.startswith("residual.trunk.") for k in weights):
        weights={k.removeprefix("residual.trunk.") for k,v in weights.items() if k.startswith("residual.trunk.")}
    parent.residual.trunk.load_state_dict(weights,strict=True)
    native_hash=fingerprint(parent.residual.trunk.state_dict())
    if a.expected_weights_hash:
        assert native_hash.startswith(a.expected_weights_hash),("native checkpoint hash mismatch",native_hash,a.expected_weights_hash)
    else:
        assert native_hash==EXPECTED[a.scale][a.lineage],("native checkpoint fingerprint mismatch",native_hash,EXPECTED[a.scale][a.lineage])
    del q,weights
    hashes={mode:load_interface(getattr(parent,mode),path,a.scale,mode,PARENT[a.scale],LEGACY_TRAIN)
            for mode,path in (("residual",a.residual),("posterior",a.posterior))}
    parent.sync_interfaces();parent.eval()
    return parent,hashes


@torch.no_grad()
@torch.no_grad()
def verify366(model,x):
    """gpu377.verify logic: laws-based causality/split/norm + generation freeze."""
    flags = snapshot_runtime_flags(model)
    model.generated=False;model.mode="calibrated_large"
    p,state=model(x,None);laws={k:v.clone() for k,v in model.last_laws.items()}
    alt=x.clone();alt[:,64:]^=1;model(alt,None);other=dict(model.last_laws)
    _,left_state=model(x[:,:64],None);first=dict(model.last_laws)
    model(x[:,64:],left_state);second=dict(model.last_laws)
    checks={k:dict(causal=float((v[:,:64]-other[k][:,:64]).abs().max()),
        split=float((v-torch.cat((first[k],second[k]),1)).abs().max()),
        norm=float((v.exp().sum(-1)-1).abs().max())) for k,v in laws.items()}
    assert all(v["causal"]<5e-5 and v["split"]<5e-4 and v["norm"]<5e-5 for v in checks.values()),checks
    protected=clone_state(state[0][-1])
    sidecar_protected=clone_state(state[1]) if isinstance(state,(tuple,list)) and len(state)>1 else None
    model.generated=True
    try:
        _,generated_state=model(x,state)
        assert state_equal(protected,generated_state[0][-1]),"prequential router state changed during generation"
        if sidecar_protected is not None:
            assert state_equal(sidecar_protected,generated_state[1]),"outer sidecar reliability changed during generation"
    finally:
        restore_runtime_flags(flags)
    return checks


def snapshot_runtime_flags(root):
    """Capture wrapper mode flags so generation cannot leak into later probes."""
    seen, stack, snapshot = set(), [root], []
    while stack:
        obj = stack.pop()
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        flags = {}
        if hasattr(obj, "generated"):
            flags["generated"] = getattr(obj, "generated")
        if hasattr(obj, "mode"):
            flags["mode"] = getattr(obj, "mode")
        if flags:
            snapshot.append((obj, flags))
        child = getattr(obj, "base", None)
        if child is not None:
            stack.append(child)
    return snapshot


def restore_runtime_flags(snapshot):
    for obj, flags in snapshot:
        for name, value in flags.items():
            setattr(obj, name, value)


def generate_incumbent(model,prompt,seed,length=32):
    """gpu377.sample logic with local state helpers (generation-freeze checked)."""
    flags = snapshot_runtime_flags(model)
    model.generated=False;state=None
    x=torch.tensor(np.unpackbits(np.frombuffer(prompt.encode(),np.uint8)),dtype=torch.long)[None]
    for i in range(0,x.shape[1],256):_,state=model(x[:,i:i+256],state)
    protected=clone_state(state[0][-1])
    sidecar_protected=clone_state(state[1])
    rng=torch.Generator().manual_seed(seed);bits=[];model.generated=True
    try:
        for _ in range(length):
            block=torch.zeros(1,8,dtype=torch.long);laws=[]
            for t in range(8):
                lp=model(block,clone_state(state))[0][0,t]
                bit=int(torch.multinomial(lp.softmax(-1),1,generator=rng))
                block[0,t]=bit;bits.append(bit);laws.append(lp)
            lp,state=model(block,state)
            assert float((lp[0]-torch.stack(laws)).abs().max())<5e-4
        assert state_equal(protected,state[0][-1]),"prequential router state changed during generation"
        assert state_equal(sidecar_protected,state[1]),"outer sidecar reliability changed during generation"
    finally:
        restore_runtime_flags(flags)
    raw=np.packbits(np.asarray(bits,np.uint8)).tobytes()
    try:raw.decode("utf8");valid=True
    except UnicodeDecodeError:valid=False
    return dict(prompt=prompt,seed=seed,temperature=1.,generated_hex=raw.hex(),
        decoded_utf8=raw.decode("utf8",errors="replace"),valid_utf8=valid,
        printable_ascii_fraction=sum(32<=v<=126 or v in (9,10,13) for v in raw)/len(raw))


def verify_checkpoint(path, expected_weights, expected_parent):
    q = torch.load(path, map_location="cpu", weights_only=True)
    meta = q.get("metadata", {})
    dist = q.get("distillation", {}) or {}
    weights = q.get("weights", {})
    fp = fingerprint(weights)
    checks = {
        "file_bytes": Path(path).stat().st_size,
        "version": meta.get("version"),
        "mode": meta.get("mode"),
        "scale": meta.get("scale"),
        "step": q.get("step"),
        "parent_bits": q.get("parent_bits"),
        "cumulative_training_bits": meta.get("cumulative_training_bits"),
        "train_sha256": meta.get("train_sha256"),
        "parent_hash": dist.get("parent_hash"),
        "weights_hash": dist.get("weights_hash"),
        "fingerprint": fp,
        "optimizer_present": "optimizer" in q,
    }
    assert checks["version"] == "3.66-gated-distill", checks
    assert checks["mode"] == "consolidation-gated", checks
    assert checks["scale"] == 50 and checks["step"] == 8192, checks
    assert checks["train_sha256"] == TRAIN, checks
    assert checks["parent_hash"] == expected_parent, checks
    assert checks["weights_hash"] == expected_weights, checks
    assert fp == expected_weights, checks
    assert checks["optimizer_present"], checks
    return checks


def generate_candidate(model, prompt, seed, length=32):
    """Autoregressive generation for the v3.79 wrapper with freeze check."""
    flags = snapshot_runtime_flags(model)
    model.generated = False
    state = None
    x = torch.tensor(np.unpackbits(np.frombuffer(prompt.encode(), np.uint8)), dtype=torch.long)[None]
    for i in range(0, x.shape[1], 256):
        _, state = model(x[:, i:i + 256], state)
    fusion_before = clone_state(state[1])
    residual_before = clone_state(state[0][-1])
    router_before = clone_state(state[0][0][-1])
    rng = torch.Generator().manual_seed(seed)
    bits = []
    model.generated = True
    try:
        for _ in range(length):
            block = torch.zeros(1, 8, dtype=torch.long)
            for t in range(8):
                lp = model(block, clone_state(state))[0][0, t]
                bit = int(torch.multinomial(lp.softmax(-1), 1, generator=rng))
                block[0, t] = bit
                bits.append(bit)
            _, state = model(block, state)
    finally:
        restore_runtime_flags(flags)
    fusion_frozen = state_equal(fusion_before, state[1])
    residual_frozen = state_equal(residual_before, state[0][-1])
    router_frozen = state_equal(router_before, state[0][0][-1])
    frozen = bool(fusion_frozen and residual_frozen and router_frozen)
    assert frozen, ("generation mutated prequential reliability state",
                    fusion_frozen, residual_frozen, router_frozen)
    raw = np.packbits(np.asarray(bits, np.uint8)).tobytes()
    try:
        decoded = raw.decode("utf8")
        valid = True
    except UnicodeDecodeError:
        decoded = raw.decode("utf8", errors="replace")
        valid = False
    return {"prompt": prompt, "seed": seed, "temperature": 1.0,
            "generated_hex": raw.hex(), "decoded_utf8": decoded,
            "valid_utf8": valid, "generated_bits": len(bits),
            "reliability_frozen": frozen,
            "fusion_state_frozen": fusion_frozen,
            "symbiotic378_state_frozen": residual_frozen,
            "symbiotic371_router_frozen": router_frozen}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", required=True, help="consol366c.pt (Modal /vol/ckpt/consol366c.pt or Kaggle input path)")
    p.add_argument("--expected-weights-hash", default=EXPECTED_WEIGHTS)
    p.add_argument("--expected-parent-hash", default=EXPECTED_PARENT)
    p.add_argument("--train", required=True)
    p.add_argument("--valid", required=True)
    p.add_argument("--legacy-train", default="../../legacy/v0.27/data/train.txt")
    p.add_argument("--dev", default="../../legacy/v0.27/data/dev.txt")
    p.add_argument("--residual", required=True)
    p.add_argument("--posterior", required=True)
    p.add_argument("--transport-cache", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--eval-bits", type=int, default=16384)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--samples", type=int, default=4, choices=(0, 4, 8))
    p.add_argument("--stateful-steps", type=int, default=1200)
    p.add_argument("--residual-steps", type=int, default=900)
    p.add_argument("--shell-steps", type=int, default=1200)
    p.add_argument("--shell-offset", type=int, default=CAL_OFFSET + CAL_BITS)
    p.add_argument("--shell-bits", type=int, default=1048576)
    p.add_argument("--multiview-steps", type=int, default=1200)
    a = p.parse_args()
    if a.device == "cuda":
        assert torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0)
        assert "T4" in gpu_name, ("Expected Tesla T4 for this handoff", gpu_name)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.manual_seed_all(36701)
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    assert operator_check() and router_check() and robust_check()
    transport_check(); symbiotic370_check(); symbiotic371_check(); symbiotic_check(); residual_check(); shell_check(); signed_shell_check(); multiview_check(); relational_check()
    assert sha(a.train) == TRAIN and sha(a.valid) == WIKI_VALID and sha(a.legacy_train) == LEGACY_TRAIN
    assert a.shell_offset >= CAL_OFFSET + CAL_BITS, "shell calibration must not reuse upstream fusion calibration bytes"
    assert a.shell_offset % 8 == 0 and a.shell_bits % 8 == 0 and a.shell_bits > 128
    assert a.shell_offset + a.shell_bits <= Path(a.train).stat().st_size * 8
    torch.set_num_threads(a.threads)

    verification = verify_checkpoint(a.parent, EXPECTED_WEIGHTS, EXPECTED_PARENT)
    print("CHECKPOINT_VERIFIED", json.dumps(verification), flush=True)

    dev, dh = rawbits(a.dev); wiki, wh = rawbits(a.valid); assert wh == WIKI_VALID
    probe = torch.tensor(dev[:128], dtype=torch.long)[None]

    ns = argparse.Namespace(scale=50, parent=a.parent, residual=a.residual,
                            posterior=a.posterior, expected_weights_hash=a.expected_weights_hash,
                            lineage="control")
    parent, interfaces = adapted_parent366(ns)
    trunk = parent.residual.trunk
    original = fingerprint(trunk.state_dict())
    assert original.startswith(a.expected_weights_hash), (original, a.expected_weights_hash)

    cpu_ref, cpu_checks = native_verify(trunk, probe)
    trunk.to(a.device)
    device_ref, device_checks = native_verify(trunk, probe.to(a.device))
    native_delta = float((cpu_ref - device_ref).abs().max())
    assert native_delta < .005, ("native CPU/device parity", native_delta)
    print("NATIVE_DEVICE_PASS", original, native_delta, device_checks, flush=True)

    primes = []
    for path, off in ((a.train, 16000000), (a.train, 32000000), (a.legacy_train, 6800000)):
        v = acquire_prime(parent, load_span(path, off, LENGTH), a.chunk)
        primes.append(v); print("ACQUIRED_PRIME", off, flush=True)
    primes = tuple(primes)
    prime_hashes = tuple(evidence_hash(v) for v in primes)

    hybrid = HybridMulti(parent, primes); hybrid.eval()
    small, large = dictionaries(a.train)
    cal = torch.tensor(span(a.train, CAL_OFFSET, CAL_BITS // 4), dtype=torch.long)[None]
    pcal, fcal, gcal = calibration_data(hybrid, small, large, cal, a.chunk)
    from evaluate362 import fit as _fit_cal
    c, cb = _fit_cal(fcal, pcal, cal); d, db = _fit_cal(gcal, pcal, cal)
    calibration = [float(-pcal.gather(-1, cal[..., None]).mean() * 8 / math.log(2)), cb, db]
    print("TRAIN_ONLY_CALIBRATION", calibration, flush=True)
    c.eval(); d.eval(); c.requires_grad_(False); d.requires_grad_(False)

    from extended363 import ExtendedEvidence
    base_model = ExtendedEvidence(hybrid, small, large, (c, d)); base_model.eval()
    raw = np.memmap(a.train, mode="r", dtype=np.uint8)
    lo = CAL_OFFSET // 8; hi = (CAL_OFFSET + CAL_BITS) // 8
    transport_raw = np.concatenate((raw[:lo], raw[hi:]))
    del raw
    transport = Transport(transport_raw, cache_dir=a.transport_cache,
                          cache_key=f"{TRAIN}:{CAL_OFFSET}:{CAL_BITS}")
    del transport_raw
    fusion_bits = torch.tensor(span(a.train, CAL_OFFSET + CAL_BITS // 4, CAL_BITS // 4), dtype=torch.long)[None]
    fusion_rows = collect(base_model, transport, fusion_bits, a.chunk)
    fusion = fit_transport([fusion_rows], "cpu")
    fusion_fp_before = fingerprint(fusion.state_dict())
    integrated = Integrated(base_model, transport, fusion); integrated.eval()
    robust_model = RobustEvidence(integrated); robust_model.eval()
    symbiotic_bits = torch.tensor(span(a.train, CAL_OFFSET + CAL_BITS // 2, CAL_BITS // 4), dtype=torch.long)[None]
    symbiotic_rows = collect_symbiotic370(robust_model, symbiotic_bits, a.chunk)
    fusion370 = fit_symbiotic(symbiotic_rows, steps=400)
    symbiotic370_model = SymbioticPredictor(robust_model, fusion370); symbiotic370_model.eval()
    symbiotic371_model = RobustSymbioticPredictor(symbiotic370_model); symbiotic371_model.eval()
    stateful_bits = torch.tensor(span(a.train, CAL_OFFSET + 3 * CAL_BITS // 4, CAL_BITS // 4), dtype=torch.long)[None]
    stateful_rows = collect_stateful(symbiotic371_model, stateful_bits, a.chunk)
    fusion3 = fit_stateful(stateful_rows, steps=a.stateful_steps)
    model = StatefulSymbioticPredictor(symbiotic371_model, fusion3); model.eval()
    residual_rows = collect_residual_calibration(symbiotic371_model, stateful_bits, a.chunk)
    fusion378 = fit_residual(residual_rows, steps=a.residual_steps)
    model378 = ResidualTransportPredictor(symbiotic371_model, fusion378); model378.eval()

    # CPU parity probe (incumbent acceptance, as in gpu377).
    trunk.to("cpu")
    cpu_parent = MultiTransfer(parent, primes); cpu_parent.eval()
    from extended363 import ExtendedEvidence as _EE
    cpu_base = _EE(cpu_parent, small, large, (c, d)); cpu_base.eval()
    cpu_robust = RobustEvidence(Integrated(cpu_base, transport, fusion)); cpu_robust.eval()
    cpu_symbiotic370 = SymbioticPredictor(cpu_robust, fusion370); cpu_symbiotic370.eval()
    cpu_symbiotic371 = RobustSymbioticPredictor(cpu_symbiotic370); cpu_symbiotic371.eval()
    cpu_model = StatefulSymbioticPredictor(cpu_symbiotic371, fusion3); cpu_model.eval()
    cpu_model(probe, None)
    laws = {k: v.clone() for k, v in cpu_model.last_laws.items()
            if k in ("native", "contextual3", "transport365", "robust367", "symbiotic370", "symbiotic371", "symbiotic377")}
    trunk.to(a.device); model(probe, None)
    parity = {k: float((v - model.last_laws[k]).abs().max()) for k, v in laws.items()}
    assert max(parity.values()) < (.02 if a.device == "cuda" else 5e-5), parity
    checks = verify366(model, probe)
    cpu_model378 = ResidualTransportPredictor(cpu_symbiotic371, fusion378); cpu_model378.eval()
    trunk.to("cpu")
    cpu_model378.mode = "symbiotic378"; cpu_model378(probe, None)
    trunk.to(a.device)
    model378.mode = "symbiotic378"; model378(probe, None)
    parity378 = {k: float((cpu_model378.last_laws[k] - model378.last_laws[k]).abs().max())
                 for k in ("symbiotic371", "symbiotic378", "transport365")}
    assert max(parity378.values()) < (.02 if a.device == "cuda" else 5e-5), parity378
    checks378 = verify366(model378, probe)
    print("HYBRID_ACCEPTANCE_PASS", json.dumps(dict(parity=parity, parity378=parity378)), flush=True)

    panels = [("wiki_valid_clean", wiki, False, True),
              ("wiki_valid_noise", wiki, True, True),
              ("dev_clean", dev, False, False),
              ("dev_noise", dev, True, False)]
    results = {k: evaluate(model, data, a.chunk, a.eval_bits, noisy, external) for k, data, noisy, external in panels}
    results378 = {k: evaluate(model378, data, a.chunk, a.eval_bits, noisy, external) for k, data, noisy, external in panels}
    incumbent_gen = {}
    prompts = (("The meaning of ", 34501), ("There was a time when ", 34502),
               ("The history of ", 34903), ("In the beginning, ", 34904),
               ("A man walked ", 35605), ("The world is ", 35606),
               ("One day, ", 35607), ("I would like ", 35608))
    if a.samples:
        model378.mode = "symbiotic378"
        incumbent_gen["symbiotic378"] = [generate_incumbent(model378, prompt, seed) for prompt, seed in prompts[:a.samples]]

    # --- Parallel repaired view + v3.79 outer sidecar ---
    model378.mode = "symbiotic378"; model378(probe, None)
    incumbent_probe = {k: v.clone() for k, v in model378.last_laws.items()
                       if k in ("transport365", "symbiotic371", "symbiotic378")}
    legacy_transport = integrated.transport
    candidate = ShellSymbioticPredictor(model378)
    assert candidate.anchor_mode == "symbiotic378"
    candidate.fusion.eval()
    # Independent calibration block: this span is not reused to fit any
    # upstream v3.77/v3.78 fusion. Its index is a strict raw-corpus prefix
    # ending exactly at shell_offset.
    shell_bits = torch.tensor(span(a.train, a.shell_offset, a.shell_bits),
                              dtype=torch.long)[None]
    shell_lo = a.shell_offset // 8
    _raw_full = np.memmap(a.train, mode="r", dtype=np.uint8)
    prefix_transport = Transport(np.asarray(_raw_full[:shell_lo]).copy())
    del _raw_full
    cal_view = HybridParallelDisjointTransportView(
        prefix_transport, before_start=None, seed_history=True
    )
    assert cal_view.preserves_incumbent is True
    integrated.transport = cal_view
    rows = collect_shell_calibration(
        candidate, shell_bits, a.chunk, index_is_strict_prefix=True
    )
    rows381, expert_names381 = collect_multiview_calibration(
        model378, shell_bits, a.chunk
    )
    split381 = int(rows381[0].shape[1] * 0.8)
    oracle381_train = multiview_oracle_diagnostics(tuple(v[:, :split381] for v in rows381), expert_names381)
    oracle381_holdout = multiview_oracle_diagnostics(tuple(v[:, split381:] for v in rows381), expert_names381)
    pairwise_oracle382_train = pairwise_oracle_diagnostics(tuple(v[:, :split381] for v in rows381))
    pairwise_oracle382_holdout = pairwise_oracle_diagnostics(tuple(v[:, split381:] for v in rows381))
    print("MULTIVIEW_ORACLE_TRAIN", json.dumps(oracle381_train), flush=True)
    print("MULTIVIEW_ORACLE_HOLDOUT", json.dumps(oracle381_holdout), flush=True)
    print("SHELL_CALIBRATION_INDEPENDENT_PREFIX_PASS",
          json.dumps({"offset_bits": a.shell_offset, "length_bits": a.shell_bits}),
          flush=True)
    integrated.transport = legacy_transport
    # Evaluation view: parallel over the incumbent compressed index; legacy
    # features byte-for-byte, all indexed bytes historical for external panels.
    eval_view = HybridParallelDisjointTransportView(legacy_transport, before_start=None, seed_history=False)
    integrated.transport = eval_view
    model378.mode = "symbiotic378"; model378(probe, None)
    for k, v in incumbent_probe.items():
        assert torch.equal(v, model378.last_laws[k]), ("parallel view changed incumbent law", k)
    print("PARALLEL_VIEW_INCUMBENT_IDENTITY_PASS", flush=True)
    candidate(probe, None)
    prefit_delta = float((candidate.last_laws["symbiotic379"]
                          - candidate.last_laws["symbiotic378"]).abs().max())
    assert prefit_delta < 1e-5, ("zero-init sidecar is not identity", prefit_delta)
    print("SHELL379_ZERO_INIT_IDENTITY", prefit_delta, flush=True)
    fitted = fit_shell_fusion(rows, steps=a.shell_steps,
                              device="cuda" if a.device == "cuda" else "cpu")
    candidate.fusion = fitted  # stay on CPU: panel/generation features are CPU tensors
    candidate_results = {k: evaluate(candidate, data, a.chunk, a.eval_bits, noisy, external)
                         for k, data, noisy, external in panels}

    # v3.80 uses the same independent calibration rows and evidence tensors,
    # replacing the common nonnegative mixture gate with signed source weights.
    candidate380 = SignedShellPredictor(model378)
    fusion380 = fit_signed_shell(
        rows, steps=a.shell_steps,
        device="cuda" if a.device == "cuda" else "cpu"
    )
    candidate380.fusion = fusion380
    candidate380_results = {
        k: evaluate(candidate380, data, a.chunk, a.eval_bits, noisy, external)
        for k, data, noisy, external in panels
    }

    # v3.81 restores the full expert ensemble that v3.79/v3.80 collapsed
    # into one anchor law. Every upstream predictive law and each repaired
    # shell remains independently visible to the source-conditioned gate.
    candidate381 = MultiViewPredictor(model378)
    assert candidate381.expert_names == expert_names381
    fusion381 = fit_multiview(
        rows381, steps=a.multiview_steps,
        device="cuda" if a.device == "cuda" else "cpu"
    )
    candidate381.fusion = fusion381
    candidate381_results = {
        k: evaluate(candidate381, data, a.chunk, a.eval_bits, noisy, external)
        for k, data, noisy, external in panels
    }

    # v3.82 relational controller: cross-expert attention plus vectorized
    # pairwise interaction correction, trained on the exact same causal rows.
    candidate382 = RelationalPredictor(model378)
    fusion382 = fit_relational(
        rows381, steps=a.multiview_steps, device="cuda" if a.device == "cuda" else "cpu"
    )
    candidate382.fusion = fusion382
    candidate382_results = {
        k: evaluate(candidate382, data, a.chunk, a.eval_bits, noisy, external)
        for k, data, noisy, external in panels
    }
    model378.mode = "symbiotic378"; model378(probe, None)
    post_panel_diff = {k: float((v - model378.last_laws[k]).abs().max()) for k, v in incumbent_probe.items()}
    print("POST_PANEL_PROBE_DIFF", post_panel_diff, flush=True)
    candidate_gen = {}
    if a.samples:
        candidate.fusion.cpu()
        candidate_gen["symbiotic379"] = [generate_candidate(candidate, prompt, seed)
                                          for prompt, seed in prompts[:a.samples]]
        candidate380_gen = [generate_candidate(candidate380, prompt, seed)
                            for prompt, seed in prompts[:a.samples]]
        candidate381_gen = [generate_candidate(candidate381, prompt, seed)
                            for prompt, seed in prompts[:a.samples]]
        candidate382_gen = [generate_candidate(candidate382, prompt, seed)
                            for prompt, seed in prompts[:a.samples]]
    else:
        candidate380_gen = []
        candidate381_gen = []
        candidate382_gen = []

    integrated.transport = legacy_transport
    model378.mode = "symbiotic378"; model378(probe, None)
    restore_diff = {k: float((v - model378.last_laws[k]).abs().max()) for k, v in incumbent_probe.items()}
    print("RESTORE_PROBE_DIFF", restore_diff, flush=True)
    assert fingerprint(fusion.state_dict()) == fusion_fp_before, "incumbent Fusion changed"
    assert fingerprint(trunk.state_dict()) == original, "trunk changed"
    assert tuple(evidence_hash(v) for v in primes) == prime_hashes
    assert (dict_hash(small), dict_hash(large)) == DICTIONARY_HASHES

    deltas = {}
    for name in results378:
        incumbent = float(results378[name]["metrics"]["symbiotic378"]["bits_per_8bits"])
        cand = float(candidate_results[name]["metrics"]["symbiotic379"]["bits_per_8bits"])
        inc_t = float(results378[name]["metrics"]["transport365"]["bits_per_8bits"])
        cand_t = float(candidate_results[name]["metrics"]["transport365"]["bits_per_8bits"])
        deltas[name] = {"anchor_sym378_bpb": incumbent, "candidate_sym379_bpb": cand,
                        "delta_bpb": cand - incumbent,
                        "transport365_incumbent": inc_t, "transport365_candidate": cand_t}
    report = {
        "runner": "hybrid366", "version": "3.82-relational366",
        "checkpoint_verification": verification,
        "incumbent_reproduction_target_transport365_wiki_clean": INCUMBENT_TRANSPORT365_WIKI_CLEAN,
        "incumbent_panels_stateful377": results,
        "incumbent_panels_residual378": results378,
        "candidate_panels_symbiotic379": candidate_results,
        "candidate_panels_symbiotic380": candidate380_results,
        "candidate_panels_symbiotic381": candidate381_results,
        "candidate_panels_symbiotic382": candidate382_results,
        "candidate_vs_anchor_deltas": deltas,
        "generation_incumbent": incumbent_gen,
        "generation_candidate_symbiotic379": candidate_gen,
        "generation_candidate_symbiotic380": candidate380_gen,
        "generation_candidate_symbiotic381": candidate381_gen,
        "generation_candidate_symbiotic382": candidate382_gen,
        "shell_steps": a.shell_steps,
        "multiview_steps": a.multiview_steps,
        "multiview_expert_names": list(expert_names381),
        "multiview_oracle_train": oracle381_train,
        "multiview_oracle_holdout": oracle381_holdout,
        "pairwise_oracle382_train": pairwise_oracle382_train,
        "pairwise_oracle382_holdout": pairwise_oracle382_holdout,
        "multiview_fit_summary": candidate381.fusion.fit_summary,
        "shell_calibration_offset_bits": a.shell_offset,
        "shell_calibration_length_bits": a.shell_bits,
        "probe_diagnostics": {"post_panel_max_diff": post_panel_diff,
                              "restore_max_diff": restore_diff},
        "fusion_fingerprint_unchanged": True,
        "trunk_fingerprint_unchanged": True,
        "seconds": time.monotonic() - start,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if a.device == "cuda" else None,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2, allow_nan=False))
    assert max(restore_diff.values()) < 1e-4, ("incumbent law changed after restore", restore_diff)
    deltas380 = {
        name: float(candidate380_results[name]["metrics"]["symbiotic380"]["bits_per_8bits"]
                    - results378[name]["metrics"]["symbiotic378"]["bits_per_8bits"])
        for name in results378
    }
    report["symbiotic380_deltas_vs_anchor"] = deltas380
    deltas381 = {
        name: float(candidate381_results[name]["metrics"]["symbiotic381"]["bits_per_8bits"]
                    - results378[name]["metrics"]["symbiotic378"]["bits_per_8bits"])
        for name in results378
    }
    report["symbiotic381_deltas_vs_anchor"] = deltas381
    Path(a.out).write_text(json.dumps(report, indent=2, allow_nan=False))
    deltas382 = {
        name: float(candidate382_results[name]["metrics"]["symbiotic382"]["bits_per_8bits"]
                    - results378[name]["metrics"]["symbiotic378"]["bits_per_8bits"])
        for name in results378
    }
    report["symbiotic382_deltas_vs_anchor"] = deltas382
    report["relational_fit_summary"] = candidate382.fusion.fit_summary
    Path(a.out).write_text(json.dumps(report, indent=2, allow_nan=False))
    print("DONE", json.dumps({"symbiotic379_deltas": deltas,
                              "symbiotic380_deltas": deltas380,
                              "symbiotic381_deltas": deltas381,
                              "symbiotic382_deltas": deltas382,
                              "transport365_wiki_clean": deltas["wiki_valid_clean"]["transport365_incumbent"]}), flush=True)


if __name__ == "__main__":
    main()
