# Author: lee-leonardo (NetID: ll37)

"""Build a KEEP matrix from a synthetic MIMIC-III patient cohort.

Add ``--train`` to demonstrate the valid prevalence-only case: training is
skipped because this tiny cohort has no positive off-diagonal pairs.
Run from the checkout with ``python -m examples.mimic3_keep_cooccurrence_matrix``.
The histories show how two diagnosis rows with the same ICD-9 code stay
distinct by ``row_id``, while an exact copy collapses.
"""

import argparse

from examples._keep_mimic_example import CONFIGS, run_example
from pyhealth.datasets import MIMIC3Dataset


def load_dataset(root, cache_dir):
    return MIMIC3Dataset(
        root=str(root),
        tables=["diagnoses_icd"],
        config_path=str(CONFIGS / "mimic3_keep.yaml"),
        cache_dir=str(cache_dir),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train", action="store_true",
        help="Run two CPU KEEP epochs with synthetic reference vectors.",
    )
    args = parser.parse_args(argv)
    return run_example(3, load_dataset, train=args.train)


if __name__ == "__main__":
    main()
