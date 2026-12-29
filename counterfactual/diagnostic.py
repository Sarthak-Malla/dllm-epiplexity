"""Compatibility entry for queued jobs. Use the diagnostic launcher for new jobs."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from counterfactual.experiments.diagnostic import main
    main()
