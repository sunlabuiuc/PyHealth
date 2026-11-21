
from pathlib import Path
from datetime import timedelta
from collections import Counter
import torch
from torch.utils.data import DataLoader
from pyhealth.datasets import MIMIC4Dataset, get_dataloader
from pyhealth.tasks import ReadmissionPredictionMIMIC4
from pyhealth.datasets.splitter import split_by_patient
from pyhealth.models import Transformer
from pyhealth.models.embedding import init_embedding_with_pretrained
from sklearn.metrics import roc_auc_score, average_precision_score
import random
import numpy as np



def main():


    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    mimic_root = (
        Path(__file__).resolve().parents[2]
        / "physionet.org"
        / "files"
        / "mimiciv"
        / "3.1"
    )

    dataset = MIMIC4Dataset(
        ehr_root=str(mimic_root),
        ehr_tables=[
            "diagnoses_icd",
            "procedures_icd",
            "prescriptions",
        ],
        num_workers=1,
    )

    task = ReadmissionPredictionMIMIC4(
        window=timedelta(days=30)
    )

    samples = dataset.set_task(task, num_workers=1)
    # print("Readmission samples:", len(samples))
    
    labels = Counter(
        int(samples[i]["readmission"].item())
        for i in range(len(samples))
    )

    train, val, test = split_by_patient(
        samples,
        ratios=(0.70, 0.15, 0.15),
        seed=42,
    )

    train_patient_ids = set(train.patient_to_index.keys())

    print(f"Training patients: {len(train_patient_ids):,}")

    with open("outputs/keep/train_patient_ids.txt", "w") as f:
        for patient_id in sorted(train_patient_ids):
            f.write(f"{patient_id}\n")

    # print(f"Train: {len(train):,}")
    # print(f"Validation: {len(val):,}")
    # print(f"Test: {len(test):,}")
    # print("Input features:", list(samples.input_processors.keys()))

    # for name, processor in samples.input_processors.items():
        # if hasattr(processor, "code_vocab"):
            # print(name, list(processor.code_vocab.items())[:10])

    # vector_path = Path(__file__).resolve().parents[1] / "outputs/keep/keep_vectors2.txt"
    vector_path = (
        Path(__file__).resolve().parents[1]
        / "outputs/keep/initialized_glove_vectors2.txt"
    )

    with open(vector_path, encoding="utf-8") as f:
        keep_codes = {line.split()[0] for line in f}

    diagnosis_codes = set(samples.input_processors["conditions"].code_vocab)
    matched = diagnosis_codes & keep_codes

    # print(f"KEEP vectors matched: {len(matched):,}")
    # print(f"Diagnosis vocabulary: {len(diagnosis_codes):,}")

    model = Transformer(
        dataset=samples,
        embedding_dim=100,
        heads=2,
        num_layers=1,
    )

    loaded = init_embedding_with_pretrained(
        embedding=model.embedding_model.embedding_layers["conditions"],
        code_vocab=samples.input_processors["conditions"].code_vocab,
        pretrained_path=str(vector_path),
        embedding_dim=100,
    )

    print(f"KEEP vectors loaded: {loaded:,}")

    train_loader = get_dataloader(train, batch_size=128, shuffle=True)
    val_loader = get_dataloader(val, batch_size=128, shuffle=False)

    model = model.to("cuda")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_val_loss = float("inf")
    patience = 2
    epochs_without_improvement = 0
    for epoch in range(1, 6):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            optimizer.zero_grad()
            loss = model(**batch)["loss"]
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for batch in val_loader:
                val_loss += model(**batch)["loss"].item()

        print(
            f"Epoch {epoch}: "
            f"train={total_loss / len(train_loader):.4f}, "
            f"val={val_loss / len(val_loader):.4f}",
            flush=True,
        )
        avg_val_loss = val_loss / len(val_loader)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_without_improvement = 0
            torch.save(
                model.state_dict(),
                "outputs/keep/best_transformer_initialized_glove_seed42.pt",
            )
            print("  Saved best model")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print("Early stopping")
            break    
    model.load_state_dict(
    torch.load("outputs/keep/best_transformer_initialized_glove_seed42.pt", weights_only=True)
    )
    model.eval()

    y_true, y_prob = [], []

    with torch.no_grad():
        for batch in val_loader:
            output = model(**batch)
            y_true.extend(output["y_true"].cpu().numpy().ravel())
            y_prob.extend(output["y_prob"].cpu().numpy().ravel())

    print("Validation AUROC:", round(roc_auc_score(y_true, y_prob), 4))
    print("Validation AUPRC:", round(average_precision_score(y_true, y_prob), 4))
if __name__ == "__main__":
    main()

