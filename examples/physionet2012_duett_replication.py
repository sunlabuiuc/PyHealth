"""Run the full DuETT replication pipeline on PhysioNet 2012.

Author: Orlando Xie (UIUC NetID: ox2).
Paper: DuETT: Dual Event Time Transformer for Electronic Health Records.
https://proceedings.mlr.press/v219/labach23a.html

Entry point for the end-to-end pipeline: dataset loading, mortality task
processing, SSL pretraining, fine-tuning and held-out evaluation. It accepts
the same options as physionet2012_mortality_duett.py::

    python examples/physionet2012_duett_replication.py --synthetic --tiny \
        --device cpu
"""

from physionet2012_mortality_duett import main

if __name__ == "__main__":
    main()
