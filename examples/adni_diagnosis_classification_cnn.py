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


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Set parameters here
    num_epochs = 200
    batch_size = 4

    dataset = ADNIDataset(root="..", tsv_filepath="..", tsv_filename="ADNI_dx.tsv", processed_data_path=os.path.abspath("../ADNI_processed"))

    samples = dataset.set_task(AdniDiagnosisClassification())

    train_dataset, val_dataset, test_dataset = split_by_patient(samples, [0.7, 0.15, 0.15])

    train_dataloader = get_dataloader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    # val_dataloader = get_dataloader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=1, pin_memory=True, persistent_workers=True)
    # test_dataloader = get_dataloader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=1, pin_memory=True, persistent_workers=True)
    # train_dataloader = get_dataloader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = get_dataloader(val_dataset, batch_size=batch_size, shuffle=False)
    test_dataloader = get_dataloader(test_dataset, batch_size=batch_size, shuffle=False)


    model = ADNICNN(dataset=samples, in_channels=1)

    trainer = Trainer(model, device=device, metrics=["accuracy", "balanced_accuracy"], enable_logging = True, output_path = "./output")

    trainer.train(train_dataloader, val_dataloader, test_dataloader, epochs=num_epochs, optimizer_class=torch.optim.SGD, optimizer_params={"lr": 0.01, "momentum": 0.9}, weight_decay=0.0, monitor="loss", monitor_criterion="min")

    y_true, y_prob = trainer.inference(test_dataloader)[:2]
    scores = multiclass_metrics_fn(y_true, y_prob, metrics=['accuracy', 'balanced_accuracy', 'roc_auc_macro_ovr'])
    scores['roc_auc_micro_ovr'] = roc_auc_score(label_binarize(y_true, classes=[0,1,2]),y_prob, average='micro')

    print(scores)

if __name__ == "__main__":
    main()