"""Run learning-rate/dropout comparisons on the existing PyHealth SleepEDFDataset.

Authors: Xiangwen Wang (xw120@illinois.edu), Qichang Liu (qichang4@illinois.edu).
Model paper: Contrastive Pretraining for Stress Detection with Multimodal
Wearable Sensor Data and Surveys (Yang, Yu, and Sano, CHIL 2025).
https://proceedings.mlr.press/v287/yang25a.html
Dataset: https://physionet.org/content/sleep-edfx/1.0.0/

This entry point delegates to
wearable/sleepedf_sleepwake_wearable_clsp.py, keeping one implementation
for both command paths. All command-line options are passed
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
            str(directory / "sleepedf_sleepwake_wearable_clsp.py"),
            run_name="__main__",
        )
    finally:
        sys.path[:] = original_path


if __name__ == "__main__":
    main()
