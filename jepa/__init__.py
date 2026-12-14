"""Causal multi-scale JEPA integration for NaNLM binarylm."""

from .model import MultiScaleJEPA, build_jepa, ema_update

__all__ = ["MultiScaleJEPA", "build_jepa", "ema_update"]
