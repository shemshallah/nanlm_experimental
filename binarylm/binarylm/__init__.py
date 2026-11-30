"""BinaryLM / NaNGenesis GPU edition.

Keep the training import lazy.  ``python -m binarylm.train`` imports the
package before executing the module; eagerly importing ``.train`` here causes
runpy to warn that the module is already in ``sys.modules``.
"""

from .model import BinaryLM, State, count_parameters
from .scan import linear_scan, naive_scan

__all__ = [
    "BinaryLM",
    "State",
    "TrainConfig",
    "Trainer",
    "count_parameters",
    "linear_scan",
    "naive_scan",
]
__version__ = "1.1.0"


def __getattr__(name: str):
    if name in ("TrainConfig", "Trainer"):
        from .train import TrainConfig, Trainer

        return {"TrainConfig": TrainConfig, "Trainer": Trainer}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
