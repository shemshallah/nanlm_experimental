"""BinaryLM / NaNGenesis GPU edition."""

from .model import BinaryLM, State, count_parameters
from .scan import linear_scan, naive_scan
from .train import TrainConfig, Trainer

__all__ = [
    "BinaryLM",
    "State",
    "TrainConfig",
    "Trainer",
    "count_parameters",
    "linear_scan",
    "naive_scan",
]
__version__ = "1.0.0"
