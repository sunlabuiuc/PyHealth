"""Run validation-selected LifeSnaps learning-rate and training-budget comparisons.

Authors: Xiangwen Wang (xw120@illinois.edu), Qichang Liu (qichang4@illinois.edu).
Paper: Contrastive Pretraining for Stress Detection with Multimodal Wearable
Sensor Data and Surveys (Yang, Yu, and Sano, CHIL 2025).
https://proceedings.mlr.press/v287/yang25a.html

This entry point delegates to the shared hyperparameter-study implementation
in wearable/lifesnaps_stressdetection_wearable_clsp_grid.py. Both paths use
one implementation. All command-line options are passed
through unchanged. Use --help for configuration and --synthetic for an offline
software check. See examples/wearable/README.md for commands, measured ablations,
output files and limitations. Synthetic scores are not scientific results.
"""

import runpy
import sys
from pathlib import Path


def main() -> None:
    """Execute the shared example with its sibling helpers available."""
    directory = Path(__file__).resolve().parent / "wearable"
    original_path = sys.path[:]
    try:
        sys.path.insert(0, str(directory))
        runpy.run_path(
            str(directory / "lifesnaps_stressdetection_wearable_clsp_grid.py"),
            run_name="__main__",
        )
    finally:
        sys.path[:] = original_path


if __name__ == "__main__":
    main()
