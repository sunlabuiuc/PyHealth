"""Georgia ECG multilabel classification with ResNet1D18.

Paper: 
    In-depth Benchmarking of Deep Neural Network Architectures
    for ECG Diagnosis
    https://proceedings.mlr.press/v149/nonaka21a.html

Real-data setup: organize ``data/georgia/g1`` through ``g11`` using the
saved ``header_paths``. WFDB must be able to read each MAT/HEA pair. If MAT
files are symlinked, metadata ``signal_file`` must point to the local path
with the corrected HEA. Prepare ``label_order.json``, ``split_seed1.npz``,
and ``normalization_seed1.npz`` under ``data/georgia_processed``. 
The preprocessing artifacts must be generated using the corrected
gain-1000 normalization procedure before running the real-data example.

    python examples/georgia_ecg_classification_resnet1d18.py --synthetic
    python examples/georgia_ecg_classification_resnet1d18.py \
        --data-root data --processed-root data/georgia_processed

Real-Data experiment: 
    Dataset: Georgia ECG (G12EC)
    Seed: 1
    Training recordings: 8260
    Validation recordings: 1038
    Test recordings: 1046
    Diagnosis labels: 30

    Model: ResNet1D18
    Optimizer: Adam
    Learning rate: 0.001
    Training batch size: 64
    Evaluation batch size: 8
    Maximum epochs: 250
    Validation interval: 5 epochs
    Early stopping: 5 validation checks

    Training stopped at epoch 70.
    Best checkpoint: epoch 45.
    Best validation Max Macro ROC-AUC: 0.895902.

    Training loss decreased from 0.52483 to 0.08833.

Test Aggregation        Macro ROC-AUC    Delta vs. Max
Max                     0.887990         0.000000
Mean                    0.890345         0.002355
Top-2 Mean              0.889806         0.001816

The reported real-data results came from a separate real-data experiment
using the corrected gain-1000 preprocessing. They are not automatically
reproduced by running this example script.

The paper reports G12EC ResNet-18 Macro ROC-AUC of 0.979 +/- 0.002
across five independent experiments. The results above are from one
fixed split and should not be interpreted as directly comparable
five-run results.

Synthetic demo scores only verify that the example pipeline runs;
they are not G12EC results.
"""

import argparse
import random

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from pyhealth.datasets import create_sample_dataset
from pyhealth.models.resnet1d_18 import ResNet1D18
from pyhealth.tasks.georgia_ecg import load_georgia_data


def predict_dataset(model, loader, codes, device):
    all_probabilities, all_labels, all_ids = [], [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch_size, windows = batch["signal"].shape[:2]
            signal = batch["signal"].reshape(batch_size * windows, 12, 1250).to(device)
            y_prob = model(signal=signal)["y_prob"]
            all_probabilities.append(
                y_prob.reshape(batch_size, windows, len(codes)).cpu()
            )
            all_labels.append(batch["labels"].cpu())
            all_ids.extend(batch["record_id"])
    return (
        torch.cat(all_probabilities),
        torch.cat(all_labels).numpy(),
        np.asarray(all_ids),
    )


def aggregate_predictions(probabilities):
    return {
        "Max": probabilities.max(dim=1).values,
        "Mean": probabilities.mean(dim=1),
        "Top-2 Mean": probabilities.topk(2, dim=1).values.mean(dim=1),
    }


def evaluate_auc(y_true, probabilities, codes):
    scores = np.asarray(probabilities)
    per_class = pd.Series(
        [roc_auc_score(y_true[:, i], scores[:, i]) for i in range(len(codes))],
        index=codes, name="ROC-AUC"
    )
    return per_class.mean(), per_class


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--synthetic", action="store_true", help="quick CPU demo")
    parser.add_argument("--data-root", help="prepared data directory")
    parser.add_argument("--processed-root", help="saved split and normalization files")
    parser.add_argument("--epochs", type=int, help="default: 2 synthetic, 250 real")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if not args.synthetic and (not args.data_root or not args.processed_root):
        parser.error("pass --synthetic or both --data-root and --processed-root")

    seed = 1
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    device = torch.device("cpu" if args.synthetic else "cuda")
    if not args.synthetic and not torch.cuda.is_available():
        parser.error("real training requires a CUDA GPU")

    if args.synthetic:
        codes = ["A", "B", "C"]
        raw_samples = []
        for i in range(24):
            labels = [codes[i % len(codes)]]
            if i % 4 == 0:
                labels.append(codes[(i + 1) % len(codes)])
            raw_samples.append({
                "patient_id": f"patient_{i}",
                "record_id": f"demo_{i}",
                "signal": torch.randn(12, 1250).tolist(),
                "labels": labels,
            })
        samples = create_sample_dataset(
            samples=raw_samples,
            input_schema={"signal": "tensor"},
            output_schema={"labels": ("multilabel", {"labels": codes})},
        )
        train = [samples[i] for i in range(12)]
        val, test = [], []
        for i in range(12, 24):
            sample = dict(samples[i])
            signal = sample["signal"]
            sample["signal"] = torch.stack([signal + 0.01 * j for j in range(8)])
            (val if i < 18 else test).append(sample)
        for dataset in (val, test):
            counts = torch.stack([sample["labels"] for sample in dataset]).sum(dim=0)
            assert ((counts > 0) & (counts < len(dataset))).all()
        model_options = {"base_width": 8, "layers": (1, 1, 1, 1)}
        epochs, batch_size, eval_batch_size = args.epochs or 2, 4, 2
        validate_every = 1
    else:
        train, val, test, codes, samples = load_georgia_data(
            data_root=args.data_root, processed_root=args.processed_root, seed=seed
        )
        assert (len(train), len(val), len(test), len(codes)) == (8260, 1038, 1046, 30)
        model_options = {}
        epochs, batch_size, eval_batch_size = args.epochs or 250, args.batch_size, 8
        validate_every = 5

    train_generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train, batch_size=batch_size, shuffle=True,
        num_workers=0, generator=train_generator, drop_last=True
    )
    val_loader = DataLoader(
        val, batch_size=eval_batch_size, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        test, batch_size=eval_batch_size, shuffle=False, num_workers=0
    )
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if not args.synthetic:
        train.rng = np.random.default_rng(seed)
    train_generator.manual_seed(seed)
    model = ResNet1D18(dataset=samples, **model_options).to(device)
    assert list(model.label_processor.label_vocab) == list(codes)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_auc, best_state, bad_checks = -1.0, None, 0
    print("Mode:", "synthetic demo" if args.synthetic else "G12EC", "device:", device)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, total_examples = 0.0, 0
        for batch in train_loader:
            optimizer.zero_grad()
            output = model(signal=batch["signal"].to(device),
                           labels=batch["labels"].to(device))
            output["loss"].backward()
            optimizer.step()
            batch_size_now = batch["labels"].shape[0]
            total_loss += float(output["loss"].detach()) * batch_size_now
            total_examples += batch_size_now
        print("Epoch", epoch, "training loss", round(total_loss / total_examples, 5))

        if epoch % validate_every == 0 or epoch == epochs:
            val_prob, val_labels, _ = predict_dataset(model, val_loader, codes, device)
            val_auc, _ = evaluate_auc(
                val_labels, aggregate_predictions(val_prob)["Max"].numpy(), codes
            )
            print("Validation Max Macro ROC-AUC:", round(val_auc, 5))
            if val_auc > best_auc:
                best_auc, bad_checks = val_auc, 0
                best_state = {name: value.detach().cpu().clone()
                              for name, value in model.state_dict().items()}
                print("Best model: epoch", epoch)
            else:
                bad_checks += 1
            if bad_checks >= 5:
                print("Early stopping at epoch", epoch)
                break

    if best_state is None:
        raise RuntimeError("No best model was selected")
    model.load_state_dict(best_state)
    test_probabilities, test_labels, test_ids = predict_dataset(
        model, test_loader, codes, device
    )
    predictions = aggregate_predictions(test_probabilities)
    metrics = {name: evaluate_auc(test_labels, values.numpy(), codes)
               for name, values in predictions.items()}
    results = pd.DataFrame({
        "Aggregation": list(metrics),
        "Macro ROC-AUC": [metrics[name][0] for name in metrics],
    })
    results["Delta vs. Max"] = (
        results["Macro ROC-AUC"] - metrics["Max"][0]
    )
    print(
        "Test windows:", tuple(test_probabilities.shape), "record IDs:", len(test_ids)
    )
    print(
        "Synthetic demo results (not G12EC):"
        if args.synthetic else "G12EC Test results:"
    )
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
