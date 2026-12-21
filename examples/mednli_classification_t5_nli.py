"""Our MedNLI experiments with T5NLI, reproducing Li et al. (2025).

Contributors: Qinxi Yu, Henry Che
Paper: "Are Clinical T5 Models Better for Clinical Text?" (ML4H 2025)
    https://proceedings.mlr.press/v259/li25a.html

The script loads MedNLIDataset, builds MedNLIClassification samples on the
official split, and fine-tunes T5NLI. We copied the authors' training setup:
Adafactor with a constant learning rate, batch size 64, 30 epochs, and we
test the epoch with the best dev accuracy. When we train on part of the data
we sample whole premises, so the 1% subset is inside the 25% subset.

You can vary the model (--model), how much training data to use
(--fractions) and the learning rate (--lrs). Every run is scored with both
greedy and constrained decoding.

Our results on real MedNLI (test accuracy %, mean +- SD over 3 seeds):

    Model      1% data         25% data       100% data      Paper 1% / 100%
    T5-Sup     78.55 +- 0.25   82.37 +- 0.85  84.76 +- 0.35  78.80 / 84.94
    FLAN-T5    79.47 +- 1.44   83.68 +- 0.95  85.63 +- 0.40  79.49 / 86.03
    MIMIC-T5   43.93 +- 16.15  82.49 +- 1.48  86.69 +- 0.28  63.87 / 86.75

    Learning rate at 1% data:
    T5-Sup     1e-4 (paper): 78.55 +- 0.25   1e-3: 71.24 +- 2.93
    FLAN-T5    1e-4 (paper): 79.47 +- 1.44   1e-3: 69.83 +- 10.97
    MIMIC-T5   1e-3 (paper): 43.93 +- 16.15  1e-4: 34.72 +- 0.81

With all the training data, our numbers are within 0.4 points of the paper
and the models rank the same way. At 1%, MIMIC-T5 only learned the task with
one of our three seeds, and lowering its learning rate didn't fix that. The
paper's learning rates worked best for all three models.

Greedy and constrained decoding ended up almost the same (within 0.06 points
in 8 of 9 settings; for MIMIC-T5 at 1%, greedy was 0.56 higher). Once the
models were trained they almost never produced an invalid label, so the
constrained decoder rarely changed anything.

Usage:
    # demo on fake data (no PhysioNet access needed, ~3 min on a CPU).
    # It just checks that everything runs; the numbers don't mean much.
    python examples/mednli_classification_t5_nli.py

    # real data
    python examples/mednli_classification_t5_nli.py --data_root /path/to/mednli \\
        --model flan-t5 --fractions 0.01 0.25 1.0 --seeds 0 1 2
"""

import argparse
import json
import os
import random
import tempfile

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # transformers 5: stay offline

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers.optimization import Adafactor

from pyhealth.datasets import MedNLIDataset, MedNLIOfficialSplit, get_dataloader
from pyhealth.models import T5NLI
from pyhealth.models.t5_nli import FLAN_TEMPLATE, T5_TEMPLATE, replace_deid_tags

# checkpoint, template, de-id rewriting, lr, lr at 1% data (paper Table 7)
MODELS = {
    "t5": ("google-t5/t5-large", T5_TEMPLATE, False, 1e-4, 1e-4),
    "flan-t5": ("google/flan-t5-large", FLAN_TEMPLATE, False, 1e-4, 1e-4),
    "mimic-t5": (None, T5_TEMPLATE, True, 1e-4, 1e-3),  # needs --checkpoint
    "t5-small": ("google-t5/t5-small", T5_TEMPLATE, False, 1e-3, 1e-3),  # demo
}


def write_synthetic_data(root: str, n: int = 48) -> None:
    """Fake MedNLI files with a simple rule, so the demo runs without data."""
    rng = random.Random(0)
    findings = ["fever", "chest pain", "a cough", "nausea", "anemia", "a rash"]
    for split, size in [("train", n), ("dev", n // 4), ("test", n // 4)]:
        with open(f"{root}/mli_{split}_v1.jsonl", "w") as f:
            for i in range(size):
                x, y = rng.sample(findings, 2)
                label = rng.choice(["entailment", "contradiction", "neutral"])
                hyp = {"entailment": f"Pt has {x}.",
                       "contradiction": f"Pt does not have {x}.",
                       "neutral": f"Pt has {y}."}[label]  # fmt: skip
                row = {"pairID": f"{split}{i}", "sentence1": f"Pt with {x}.",
                       "sentence2": hyp, "gold_label": label}  # fmt: skip
                f.write(json.dumps(row) + "\n")


def sample_fraction(train, fraction: float, seed: int) -> np.ndarray:
    """Keeps a fraction of premises (with all their hypotheses), like the paper.

    Premises are shuffled by the seed only, so every model gets the same
    subset and smaller fractions are nested in larger ones.
    """
    premises = [s["premise"] for s in train]
    unique = sorted(set(premises))
    order = np.random.default_rng(seed).permutation(len(unique))
    keep = {unique[i] for i in order[: max(1, round(fraction * len(unique)))]}
    return np.array([i for i, p in enumerate(premises) if p in keep])


@torch.no_grad()
def evaluate(model, loader, bf16: bool) -> dict:
    """Accuracy, macro-F1 and invalid rate for greedy and constrained decoding."""
    model.eval()
    gold, preds = [], {"greedy": [], "constrained": []}
    for batch in loader:
        gold += batch["label"].view(-1).tolist()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            for decoding in preds:
                preds[decoding] += model.predict(decoding, **batch)["pred"].tolist()
    return {
        d: {
            "accuracy": accuracy_score(gold, p),
            # invalid outputs (-1) count as wrong for every class
            "macro_f1": f1_score(
                gold, p, labels=[0, 1, 2], average="macro", zero_division=0
            ),
            "invalid_rate": float(np.mean(np.array(p) == -1)),
        }
        for d, p in preds.items()
    }


def run(parts, model_key: str, checkpoint: str, fraction, seed, lr, args) -> dict:
    """Trains one configuration and tests the epoch with the best dev accuracy."""
    train, dev, test = parts
    _, template, deid, _, _ = MODELS[model_key]
    torch.manual_seed(seed)
    subset = train.subset(sample_fraction(train, fraction, seed))
    loader = get_dataloader(subset, batch_size=64, shuffle=True, seed=seed)

    model = T5NLI(
        train,
        model_name=checkpoint,
        template=template,
        text_preprocess=replace_deid_tags if deid else None,
    )
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    bf16 = torch.cuda.is_available()
    optimizer = Adafactor(
        model.parameters(), lr=lr, scale_parameter=False, relative_step=False
    )

    best_acc, best_epoch, best_state = -1.0, 0, None
    for epoch in range(args.epochs):
        model.train()
        for batch in loader:
            # batch 64 = 4 micro-batches of 16, to fit T5-large in GPU memory
            n = len(batch["premise"])
            for i in range(0, n, 16):
                chunk = {k: v[i : i + 16] for k, v in batch.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                    loss = model(**chunk)["loss"] * len(chunk["premise"]) / n
                loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        acc = evaluate(model, get_dataloader(dev, 64), bf16)["greedy"]["accuracy"]
        print(f"  epoch {epoch}: dev acc {acc:.4f}")
        if acc > best_acc:
            best_acc, best_epoch = acc, epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    test_metrics = evaluate(model, get_dataloader(test, 64), bf16)
    return {"model": model_key, "fraction": fraction, "lr": lr, "seed": seed,
            "best_epoch": best_epoch, "test": test_metrics}  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", help="MedNLI folder; omit for synthetic data")
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--checkpoint", help="needed for mimic-t5 (Clinical-T5)")
    parser.add_argument("--fractions", type=float, nargs="+")
    parser.add_argument("--lrs", type=float, nargs="+", help="default: paper's")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()

    if args.data_root is None:  # demo settings
        args.data_root = tempfile.mkdtemp()
        write_synthetic_data(args.data_root)
        args.model = args.model or "t5-small"
        args.fractions = args.fractions or [0.25, 1.0]
        args.lrs = args.lrs or [1e-3, 1e-4]
        args.epochs = args.epochs or 2
    args.model = args.model or "flan-t5"
    args.fractions = args.fractions or [0.01, 0.25, 1.0]
    args.epochs = args.epochs or 30
    checkpoint = args.checkpoint or MODELS[args.model][0]

    dataset = MedNLIDataset(root=args.data_root)
    parts = dataset.set_task(split=MedNLIOfficialSplit())

    rows = []
    for seed in args.seeds:
        for fraction in args.fractions:
            *_, paper_lr, paper_lr_1pct = MODELS[args.model]
            for lr in args.lrs or [paper_lr_1pct if fraction <= 0.01 else paper_lr]:
                print(f"{args.model} fraction={fraction} lr={lr} seed={seed}")
                r = run(parts, args.model, checkpoint, fraction, seed, lr, args)
                rows.append(
                    {"fraction": fraction, "lr": lr, "seed": seed}
                    | {
                        f"{d}_{m}": v
                        for d, ms in r["test"].items()
                        for m, v in ms.items()
                    }
                )

    cols = ["greedy_accuracy", "constrained_accuracy", "greedy_invalid_rate"]
    summary = pd.DataFrame(rows).groupby(["fraction", "lr"])[cols].agg(["mean", "std"])
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
