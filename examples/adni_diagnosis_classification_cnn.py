"""
    Authors: Anna Clark (GTID: aclark339) and Ananya Kulkarni (GTID: akulkarni351)
    Paper: On the design of convolutional neural networks for automatic detection of Alzheimer's disease (Liu et al., 2019)
    Paper Link: https://arxiv.org/abs/1911.03740
    Description: 3-D CNN for multiclass classification from T-1 weighted brain MRI, implementing the Liu et al. (2019) architecture.

    Loads Clinica 't1-volume' preprocessing outputs with ADNIDataset, builds one sample per scan session with ADNIDiagnosisClassification, splits by patient (70/15/15), trains ADNICNN and prints test metrics.

    Data: ADNI access is restricted; see the ADNIDataset docs for download and Clinica preprocessing.

    Small run example (CPU):
    python examples/adni_diagnosis_classification_cnn.py --data_dir <folder with ADNI_dx.tsv> --epochs 1 --widening_factor 1

    Full run example (GPU recommended):
    python examples/adni_diagnosis_classification_cnn.py --data-dir <folder with ADNI_dx.tsv> --caps-dir <folder with processed MRI files> --epochs 200 --num-workers 4 --device cuda

"""

import argparse
import os
from pyhealth.datasets.adni import ADNIDataset
from pyhealth.tasks.adni_diagnosis_classification import AdniDiagnosisClassification
from pyhealth.models.adni_cnn import ADNICNN
from pyhealth.datasets import split_by_patient, get_dataloader
from pyhealth.trainer import Trainer
from pyhealth.metrics import multiclass_metrics_fn
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_auc_score
import torch
import random
import numpy as np

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--caps-dir", required=True)
    parser.add_argument("--output-dir", default='./output')
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default = 2)
    parser.add_argument("--widening-factor", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    dataset = ADNIDataset(root=args.data_dir, tsv_filepath=args.data_dir, tsv_filename="ADNI_dx.tsv",
                          processed_data_path=args.caps_dir)

    samples = dataset.set_task(AdniDiagnosisClassification())

    train_dataset, val_dataset, test_dataset = split_by_patient(samples, [0.7, 0.15, 0.15])

    train_dataloader = get_dataloader(train_dataset, shuffle=True, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=args.device.startswith("cuda"))
    val_dataloader = get_dataloader(val_dataset, shuffle=False, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=args.device.startswith("cuda"))
    test_dataloader = get_dataloader(test_dataset, shuffle=False, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=args.device.startswith("cuda"))

    model = ADNICNN(dataset=samples, in_channels=1, widening_factor=args.widening_factor)

    trainer = Trainer(model, device=args.device, metrics=["accuracy", "balanced_accuracy"], output_path = args.output_dir)

    trainer.train(train_dataloader, val_dataloader, test_dataloader, epochs=args.epochs, optimizer_class=torch.optim.SGD, optimizer_params={"lr": 0.01, "momentum": 0.9}, weight_decay=0.0, monitor="loss", monitor_criterion="min")

    y_true, y_prob = trainer.inference(test_dataloader)[:2]
    metrics  =  ['accuracy', 'balanced_accuracy']
    class_present =  np.unique(y_true)
    if len(class_present) == y_prob.shape[1]:
        metrics.append('roc_auc_macro_ovr')

    scores = multiclass_metrics_fn(y_true, y_prob, metrics=metrics)
    if 'roc_auc_macro_ovr' in metrics:
        scores['roc_auc_micro_ovr'] = roc_auc_score(label_binarize(y_true, classes=[0,1,2]),y_prob, average='micro')

    print(scores)

if __name__ == "__main__":
    main()