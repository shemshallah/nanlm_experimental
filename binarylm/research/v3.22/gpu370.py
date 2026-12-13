"""v3.70 fast T4 entry point: train/evaluate only the transport-primary symbiotic predictor."""
import sys
from gpu367 import main

if __name__ == "__main__":
    if "--symbiotic-only" not in sys.argv:
        sys.argv.append("--symbiotic-only")
    if "--eval-bits" not in sys.argv:
        sys.argv.extend(("--eval-bits", "16384"))
    if "--samples" not in sys.argv:
        sys.argv.extend(("--samples", "1"))
    main()
