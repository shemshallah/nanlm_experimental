"""Build compact native-bank latent signatures for the Transport-JEPA sidecar.

The selected bank input is projected with the same frozen low-rank codec used
at query time, L2-normalized, and stored as int8 in a memory-mapped .npy file.
One row is written per raw byte boundary. This script does not build a second
transport index; pass the resulting table to TransportJEPAIndex together with
the existing transport365.Transport object.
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

from nangenesis341 import NaNGenesis
from backend342 import configure
from transport_jepa import TransportJEPAAdapter


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, help="training-only raw byte corpus")
    parser.add_argument("--checkpoint", required=True, help="existing NaNGenesis checkpoint")
    parser.add_argument("--out", required=True, help="output int8 .npy latent table")
    parser.add_argument("--scale", type=int, choices=(50, 128), default=50)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--backend", choices=("reference", "cached"), default="reference")
    parser.add_argument("--chunk-bytes", type=int, default=32)
    parser.add_argument("--bank-index", type=int, default=1)
    parser.add_argument("--signature-dim", type=int, default=16)
    parser.add_argument("--signature-seed", type=int, default=38101)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    raw_path = Path(args.raw)
    checkpoint_path = Path(args.checkpoint)
    out_path = Path(args.out)
    if args.chunk_bytes < 1 or args.signature_dim < 1 or args.bank_index < 0:
        raise ValueError("invalid memory-build dimensions")
    raw = np.memmap(raw_path, dtype=np.uint8, mode="r")
    if len(raw) <= 16 or len(raw) >= 2**32:
        raise ValueError("raw corpus must contain 17..2^32-1 bytes")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    weights = payload.get("weights", payload.get("state_dict"))
    if weights is None:
        raise ValueError("checkpoint contains no weights/state_dict")
    saved_scale = payload.get("metadata", {}).get("scale")
    if saved_scale is not None and saved_scale != args.scale:
        raise ValueError(f"checkpoint scale {saved_scale} does not match {args.scale}")

    model = NaNGenesis(args.scale)
    model.load_state_dict(weights, strict=True)
    model.to(device).eval()
    configure(model, args.backend, False)
    if not hasattr(model, "core") or not hasattr(model.core, "banks"):
        raise RuntimeError("native model does not expose core.banks")
    if args.bank_index >= len(model.core.banks):
        raise IndexError("bank index outside native core")
    bank = model.core.banks[args.bank_index]
    qkv = getattr(bank, "qkv", None)
    if qkv is None or not hasattr(qkv, "weight"):
        raise RuntimeError("selected bank does not expose the expected qkv.weight")
    bank_dim = int(qkv.weight.shape[-1])
    adapter = TransportJEPAAdapter(
        args.signature_dim, bank_dim=bank_dim,
        signature_seed=args.signature_seed,
    ).to(device).eval()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = np.lib.format.open_memmap(
        out_path, mode="w+", dtype=np.int8,
        shape=(len(raw) + 1, args.signature_dim),
    )
    table[0] = 0
    state = None
    captured = []
    captured_groups = []

    def capture_groups(module, inputs):
        if not inputs or not torch.is_tensor(inputs[0]):
            raise RuntimeError("native core pre-hook did not receive raw groups")
        captured_groups.append(inputs[0].detach())

    def capture_bank_input(module, inputs):
        if not inputs or not torch.is_tensor(inputs[0]):
            raise RuntimeError("bank pre-hook did not receive a tensor")
        captured.append(inputs[0].detach())

    group_handle = model.core.register_forward_pre_hook(capture_groups)
    handle = bank.register_forward_pre_hook(capture_bank_input)
    started = time.monotonic()
    bytes_per_chunk = args.chunk_bytes
    try:
        with torch.no_grad():
            for start in range(0, len(raw), bytes_per_chunk):
                end = min(len(raw), start + bytes_per_chunk)
                block = np.asarray(raw[start:end])
                bits = np.unpackbits(block)[None, :]
                tokens = torch.from_numpy(bits.copy()).long().to(device)
                captured.clear()
                captured_groups.clear()
                result = model(tokens, state)
                state = result[1]
                if len(captured) != 1:
                    raise RuntimeError(
                        f"expected one selected-bank capture, observed {len(captured)}"
                    )
                if len(captured_groups) != 1:
                    raise RuntimeError(
                        f"expected one native-core group capture, observed {len(captured_groups)}"
                    )
                activation = captured[0]
                raw_groups = captured_groups[0]
                if activation.ndim != 3 or activation.shape[0] != 1:
                    raise RuntimeError(f"unexpected bank input shape {tuple(activation.shape)}")
                expected_bits = (end - start) * 8
                if raw_groups.ndim != 2 or raw_groups.shape != activation.shape[:2]:
                    raise RuntimeError(
                        "native core groups and selected-bank inputs must share [lanes, steps]"
                    )
                if activation.shape[1] * activation.shape[0] != expected_bits:
                    raise RuntimeError(
                        "selected bank must expose one state per input bit across phase lanes: "
                        f"{activation.shape[0]}x{activation.shape[1]} for {expected_bits} bits"
                    )
                if activation.shape[-1] != bank_dim:
                    raise RuntimeError("bank activation width changed unexpectedly")
                # Native banks are arranged as interleaved phase lanes, not
                # chronological bit order. Match the live provider exactly:
                # [lanes, lane_steps, D] -> [time, lanes, D] -> [bits, D].
                chronological = activation.reshape(
                    1, activation.shape[0], activation.shape[1], bank_dim
                ).permute(0, 2, 1, 3).reshape(1, expected_bits, bank_dim)
                # A byte's boundary signature is the final bit-level bank
                # input, exactly as used by the causal online provider.
                byte_states = chronological.reshape(
                    1, end - start, 8, bank_dim
                )[:, :, -1, :].float()
                signature = adapter.query_signature(byte_states).squeeze(0)
                quantized = torch.round(signature.clamp(-1, 1) * 127.0)
                table[start + 1:end + 1] = quantized.to(torch.int8).cpu().numpy()
                if end == len(raw) or end % max(bytes_per_chunk * 4096, 1) == 0:
                    table.flush()
                    elapsed = max(time.monotonic() - started, 1e-9)
                    print(
                        "MEMORY_BUILD", end, "/", len(raw),
                        "bytes", "rate", round(end / elapsed, 1), "bytes/s",
                        flush=True,
                    )
    finally:
        handle.remove()
        group_handle.remove()
        table.flush()

    metadata = {
        "format": "transport-jepa-int8-v1",
        "raw_path_name": raw_path.name,
        "raw_bytes": int(len(raw)),
        "raw_sha256": sha256(raw_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "scale": args.scale,
        "bank_index": args.bank_index,
        "bank_dim": bank_dim,
        "signature_dim": args.signature_dim,
        "signature_seed": args.signature_seed,
        "latent_dtype": "int8",
        "latent_scale": 1.0 / 127.0,
        "latent_shape": [int(len(raw) + 1), int(args.signature_dim)],
        "byte_alignment": "final bit-level bank input at each raw-byte boundary",
        "seconds": time.monotonic() - started,
        "torch_version": str(torch.__version__),
        "device": args.device,
        "backend": args.backend,
    }
    metadata_path = out_path.with_suffix(out_path.suffix + ".json")
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False))
    codec_path = out_path.with_suffix(out_path.suffix + ".codec.pt")
    torch.save({
        "signature_weight": adapter.signature_weight.detach().cpu(),
        "bank_dim": bank_dim,
        "signature_dim": args.signature_dim,
        "signature_seed": args.signature_seed,
    }, codec_path)
    print("TRANSPORT_JEPA_MEMORY_BUILD_PASS", json.dumps(metadata, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
