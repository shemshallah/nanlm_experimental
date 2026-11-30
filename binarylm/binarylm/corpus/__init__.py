"""Corpus sources, text utilities, and phase builders."""

from .build import PHASES, PhaseConfig, build_phase
from .text import encode_bits, load_pools, pack_bits, unpack_bits

__all__ = [
    "PHASES",
    "PhaseConfig",
    "build_phase",
    "encode_bits",
    "load_pools",
    "pack_bits",
    "unpack_bits",
]
