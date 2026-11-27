"""Smoke test for DKAFT (SVGP, no censoring) on synthetic data."""
import argparse

import numpy as np

from pyhealth.datasets import create_sample_dataset, get_dataloader  # VERIFY imports
from dkaft import DKAFT
from dkaft_train import evaluate, make_split_indices, train_dkaft

parser = argparse.ArgumentParser()
parser.add_argument("--dml", action=argparse.BooleanOptionalAction, default=True,
                    help="toggle metric-learning pre-training (--no-dml to skip)")
args = parser.parse_args()

rng = np.random.default_rng(0)
N, T, F_SEQ, F_STA = 2000, 8, 5, 3
NOISE_SD = 0.3

# Target design (log time). Most of the predictable signal is in the SEQUENCE and is
# order-dependent, so a model that ignores the RNN, or just averages over time, cannot reach
# the ceiling:
#   0.9 * mean of feature 0 over the last 3 steps    variance 0.27
#   0.4 * (feature 1 at last step - at first step)   variance 0.32
#   0.4 * static feature 0                           variance 0.16
#   noise, sd 0.3                                    variance 0.09
# Max achievable R^2 = (0.27 + 0.32 + 0.16) / 0.84 = 0.893; a static-only model gets ~0.19.
signal_all, logt_all, samples = [], [], []
for i in range(N):
    seq = rng.normal(size=(T, F_SEQ))
    sta = rng.normal(size=F_STA)
    signal = 1.0 + 0.9 * seq[-3:, 0].mean() + 0.4 * (seq[-1, 1] - seq[0, 1]) + 0.4 * sta[0]
    log_t = signal + NOISE_SD * rng.normal()
    signal_all.append(signal)
    logt_all.append(log_t)
    samples.append(
        {
            "patient_id": f"p{i}", "visit_id": f"v{i}",
            "seq": seq.tolist(), "static": sta.tolist(),
            "time": float(np.exp(log_t)),  # every time-to-event is observed
        }
    )

# Processor aliases ("tensor", "regression") are the most likely thing to need adjusting.
dataset = create_sample_dataset(
    samples=samples,
    input_schema={"seq": "tensor", "static": "tensor"},
    output_schema={"time": "regression"},
    dataset_name="synthetic_tte",
)

splits = make_split_indices(N, fold=0)  # same scheme as the original data_utils

te = splits[2]
sig, lt = np.array(signal_all)[te], np.array(logt_all)[te]
oracle_r2 = 1 - np.sum((lt - sig) ** 2) / np.sum((lt - lt.mean()) ** 2)
print(f"Oracle R2 on the test split (true noise-free signal): {oracle_r2:.3f}; "
      f"best possible MSE ~ {NOISE_SD ** 2:.2f}")
train_ds, val_ds, test_ds = (dataset.subset(s) for s in splits)  # or PyHealth's split helpers
train_dl = get_dataloader(train_ds, batch_size=32, shuffle=True)
val_dl = get_dataloader(val_ds, batch_size=32, shuffle=False)
test_dl = get_dataloader(test_ds, batch_size=32, shuffle=False)

model = DKAFT(dataset, seq_keys=["seq"], static_keys=["static"], mask_mode="none")

# Pipeline: [DML pre-training if --dml] -> init_gp (4 batches x 32 = 128 inducing points) -> fit.
train_dkaft(
    model, train_dl, val_dl,
    use_dml=args.dml, num_batches=4, num_train=len(splits[0]),
    dml_kwargs=dict(epochs=20, patience=5),
    fit_kwargs=dict(epochs=60, patience=15, start_save_epoch=10),
)
print(f"DML={args.dml} test:", evaluate(model, test_dl))
