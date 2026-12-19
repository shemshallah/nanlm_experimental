"""Test-only namespace bootstrap to avoid importing the optional torch model package."""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path


def bootstrap() -> None:
    root = Path(__file__).resolve().parent
    package = sys.modules.get("binarylm")
    if package is None or not hasattr(package, "__path__"):
        package = types.ModuleType("binarylm")
        package.__path__ = [str(root)]
        package.__package__ = "binarylm"
        sys.modules["binarylm"] = package
    adapters = sys.modules.get("binarylm.adapters")
    if adapters is None:
        adapters = types.ModuleType("binarylm.adapters")
        adapters.__path__ = [str(root / "adapters")]
        adapters.__package__ = "binarylm.adapters"
        sys.modules["binarylm.adapters"] = adapters
