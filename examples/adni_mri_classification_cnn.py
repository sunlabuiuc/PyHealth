"""
Authors: Anna Clark (GTID: aclark339) and Ananya Kulkarni (GTID: akulkarni351)
Paper: On the design of convolutional neural networks for automatic detection of
    Alzheimer's disease (Liu et al., 2019)
Paper Link: https://arxiv.org/abs/1911.03740
Description: Loads Clinica 't1-volume' preprocessing outputs with ADNIDataset, builds
    one sample per session with AdniMRIClassification, splits by patient (70/15/15),
    trains ADNICNN and prints test metrics.

Data: ADNI access is restricted; see the ADNIDataset docs for details.

Synthetic run example (CPU, no ADNI needed):
    python examples/adni_mri_classification_cnn.py --synthetic --widening-factor 1

Full run example (GPU recommended):
    python examples/adni_mri_classification_cnn.py \
    --data-dir <folder with ADNI_dx.tsv> \
    --caps-dir <folder with processed MRI files> \
    --epochs 200 --num-workers 4 --device cuda

"""

import argparse
from pyhealth.datasets.adni import ADNIDataset
from pyhealth.tasks.adni_mri_classification import AdniMRIClassification
from pyhealth.models.adni_cnn import ADNICNN
from pyhealth.datasets import split_by_patient, get_dataloader
from pyhealth.trainer import Trainer
from pyhealth.metrics import multiclass_metrics_fn
from pyhealth.utils import set_seed
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_auc_score
import torch
import numpy as np
import os
import tempfile
import nibabel as nib
import pandas as pd

def make_synthetic_adni(
        out_dir: str = "synthetic_adni",
        n_per_class: int = 20,
        shape: tuple = (96, 96, 96),
        seed: int = 42):
    """Write a synthetic ADNI TSV and random NIFTI volumes"""
    rng = np.random.default_rng(seed)
    rows = []
    for diagnosis in ["CN", "MCI", "AD"]:
        for _ in range(n_per_class):
            i = len(rows)
            pid, sid = f"sub-ADNI{i:03d}S{i:04d}", "ses-M000"
            folder = os.path.join(
                out_dir, "subjects", pid, sid, "t1", "spm",
                "segmentation", "normalized_space")
            os.makedirs(folder, exist_ok=True)
            volume = rng.random(shape, dtype=np.float32)
            filename = f"{pid}_{sid}_space-Ixi549Space_T1w.nii.gz"
            nib.save(nib.Nifti1Image(volume, np.eye(4)), os.path.join(folder, filename))
            rows.append(
                {"participant_id": pid, "session_id": sid, "diagnosis": diagnosis}
            )
    tsv_path = os.path.join(out_dir, "ADNI_dx.tsv")
    pd.DataFrame(rows).to_csv(tsv_path, sep="\t", index=False)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir")
    parser.add_argument("--caps-dir")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--output-dir", default='./output')
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default = 2)
    parser.add_argument("--widening-factor", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    if args.synthetic:
        args.data_dir = tempfile.mkdtemp(prefix="adni_synthetic_")
        args.caps_dir = args.data_dir
        make_synthetic_adni(args.data_dir, seed=args.seed)
    elif args.data_dir is None or args.caps_dir is None:
        parser.error("--data-dir and --caps-dir not provided.")

    dataset = ADNIDataset(
        root=args.data_dir,
        tsv_filepath=args.data_dir,
        tsv_filename="ADNI_dx.tsv",
        processed_data_path=args.caps_dir)

    samples = dataset.set_task(AdniMRIClassification())

    train_dataset, val_dataset, test_dataset = split_by_patient(
        samples, [0.7, 0.15, 0.15], seed=args.seed
    )

    train_dataloader = get_dataloader(
        train_dataset, shuffle=True, batch_size = args.batch_size,
        num_workers=args.num_workers, pin_memory=args.device.startswith("cuda"))
    val_dataloader = get_dataloader(
        val_dataset, shuffle=False, batch_size=args.batch_size,
        num_workers=args.num_workers, pin_memory=args.device.startswith("cuda"))
    test_dataloader = get_dataloader(
        test_dataset, shuffle=False, batch_size=args.batch_size,
        num_workers=args.num_workers, pin_memory=args.device.startswith("cuda"))

    model = ADNICNN(
        dataset=samples, in_channels=1, widening_factor=args.widening_factor
    )

    trainer = Trainer(
        model,
        device=args.device,
        metrics=["accuracy","balanced_accuracy"],
        output_path = args.output_dir
    )

    trainer.train(
        train_dataloader,
        val_dataloader,
        test_dataloader,
        epochs=args.epochs,
        optimizer_class=torch.optim.SGD,
        optimizer_params={"lr": 0.01, "momentum": 0.9},
        weight_decay=0.0,
        monitor="loss",
        monitor_criterion="min"
    )

    y_true, y_prob = trainer.inference(test_dataloader)[:2]
    metrics  =  ['accuracy', 'balanced_accuracy']
    class_present =  np.unique(y_true)
    if len(class_present) == y_prob.shape[1]:
        metrics.append('roc_auc_macro_ovr')

    scores = multiclass_metrics_fn(y_true, y_prob, metrics=metrics)
    if 'roc_auc_macro_ovr' in metrics:
        scores['roc_auc_micro_ovr'] = roc_auc_score(
            label_binarize(y_true, classes=[0,1,2]),y_prob, average='micro'
        )

    print(scores)

if __name__ == "__main__":
    main()