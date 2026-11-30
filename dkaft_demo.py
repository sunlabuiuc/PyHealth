"""Smoke test for DKAFT on synthetic, right-censored data.

    python dkaft_demo.py                          # svgp, censoring, DML
    python dkaft_demo.py --head ppgp --no-dml
    python dkaft_demo.py --no-censoring
"""
import argparse

import numpy as np

from pyhealth.datasets import create_sample_dataset, get_dataloader  # VERIFY
from pyhealth.models import DKAFT
from dkaft_train import (
    concordance_index,
    evaluate,
    make_split_indices,
    train_dkaft,
)

parser = argparse.ArgumentParser()
parser.add_argument("--head", choices=["svgp", "ppgp", "linear"], default="svgp")
parser.add_argument("--dml", action=argparse.BooleanOptionalAction, default=True,
                    help="metric-learning pre-training (--no-dml to skip)")
parser.add_argument("--censoring", action=argparse.BooleanOptionalAction,
                    default=True, help="right-censor part of the samples")
parser.add_argument("--mc-dropout", type=float, default=0.0,
                    help="MC Dropout rate for --head linear (paper: 0.2)")
args = parser.parse_args()

rng = np.random.default_rng(0)
N, T, F_SEQ, F_STA = 2000, 8, 5, 3
NOISE_SD, CENSOR_SCALE = 0.3, 8.0

# Target design (log time). Most of the predictable signal is in the SEQUENCE and is
# order-dependent, so a model that ignores the RNN cannot reach the ceiling:
#   0.9 * mean of feature 0 over the last 3 steps    variance 0.27
#   0.4 * (feature 1 at last step - at first step)   variance 0.32
#   0.4 * static feature 0                           variance 0.16
#   noise, sd 0.3                                    variance 0.09
# Max R^2 (uncensored) = 0.893; a static-only model gets ~0.19.
# Censoring: time = min(T, C) with C ~ Exponential(scale=8) (roughly a third censored).
signal_all, time_all, event_all, samples = [], [], [], []
for i in range(N):
    seq = rng.normal(size=(T, F_SEQ))
    sta = rng.normal(size=F_STA)
    signal = 1.0 + 0.9 * seq[-3:, 0].mean() + 0.4 * (seq[-1, 1] - seq[0, 1]) \
        + 0.4 * sta[0]
    true_t = float(np.exp(signal + NOISE_SD * rng.normal()))
    cens_t = float(rng.exponential(scale=CENSOR_SCALE))
    if args.censoring and cens_t < true_t:
        time, event = cens_t, 0   # right-censored: we only know T > cens_t
    else:
        time, event = true_t, 1
    signal_all.append(signal)
    time_all.append(time)
    event_all.append(event)
    samples.append(
        {
            "patient_id": f"p{i}", "visit_id": f"v{i}",
            "seq": seq.tolist(), "static": sta.tolist(),
            "duration": time, "event": event,
        }
    )
print(f"censoring rate: {1 - np.mean(event_all):.2f}")

# Processor aliases ("tensor", "regression", "binary") may need adjusting.
dataset = create_sample_dataset(
    samples=samples,
    input_schema={"seq": "tensor", "static": "tensor"},
    output_schema={"duration": "tensor", "event": "tensor"},
    dataset_name="synthetic_tte",
)

splits = make_split_indices(N, fold=0)  # same scheme as the original data_utils
te = splits[2]
oracle_c = concordance_index(
    np.array(signal_all)[te], np.log(np.array(time_all)[te]),
    np.array(event_all)[te],
)
print(f"Oracle C-index on the test split (true noise-free signal): {oracle_c:.3f}")

train_ds, val_ds, test_ds = (dataset.subset(s) for s in splits)  # VERIFY
train_dl = get_dataloader(train_ds, batch_size=32, shuffle=True)
val_dl = get_dataloader(val_ds, batch_size=32, shuffle=False)
test_dl = get_dataloader(test_ds, batch_size=32, shuffle=False)

# num_inducing = 4 batches x 32 = 128, like the original's num_batches x batch_size.
model = DKAFT(
    dataset, seq_keys=["seq"], static_keys=["static"], event_key="event",
    num_inducing=128, head=args.head, mc_dropout=args.mc_dropout,
)

train_dkaft(
    model, train_dl, val_dl,
    use_dml=args.dml, num_train=len(splits[0]),
    dml_kwargs=dict(epochs=20, patience=5, verbose=True),
    epochs=60, patience=15,
)
print(f"head={args.head} DML={args.dml} censoring={args.censoring} test:",
      evaluate(model, test_dl))
