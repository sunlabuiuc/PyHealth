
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
import argparse


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate KEEP embeddings on MIMIC-IV readmission prediction"
    )

    parser.add_argument(
        "--embedding",
        choices=["random", "glove", "initialized_glove", "keep"],
        required=True,
        help="Embedding initialization method",
    )
    parser.add_argument(
        "--output-dir", "--vector-dir",
        type=Path,
        default=None,
        help="Custom embedding and checkpoint directory",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )

    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Load the saved checkpoint and evaluate the held-out test set",
    )

    parser.add_argument(
        "--experiment", choices=["legacy", "reproduction"],
        default="reproduction", help="Select embedding and checkpoint directory",
    )

    args = parser.parse_args()

    embedding_method = args.embedding
    
    seed = args.seed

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

    root = Path(__file__).resolve().parents[1] / "outputs" / "keep"

    if args.output_dir is not None:
        output_dir = args.output_dir
    else:
        output_dir = root / "reproduction" if args.experiment == "reproduction" else root

    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.evaluate_only and args.output_dir is None:
        with (output_dir / "train_patient_ids.txt").open("w") as f:
            for patient_id in sorted(train_patient_ids):
                f.write(f"{patient_id}\n")

    suffix = "2" if args.experiment == "legacy" else ""
    embedding_files = {
        method: f"{method}_vectors{suffix}.txt"
        for method in ("glove", "initialized_glove", "keep")
    }

    vector_path = (
        output_dir / embedding_files[embedding_method]
        if embedding_method != "random"
        else None
    )

    checkpoint_path = output_dir / (
        f"best_transformer_{embedding_method}_seed{seed}.pt"
    )


    # with open(vector_path, encoding="utf-8") as f:
    #     keep_codes = {line.split()[0] for line in f}

    # diagnosis_codes = set(samples.input_processors["conditions"].code_vocab)
    # matched = diagnosis_codes & keep_codes


    if not args.evaluate_only and vector_path is not None and not vector_path.is_file():
        raise FileNotFoundError(f"Vectors not found: {vector_path}")

    if args.evaluate_only and not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. "
            "Check the filename of your existing checkpoint."
        )

    model = Transformer(
        dataset=samples,
        embedding_dim=100,
        heads=2,
        num_layers=1,
    )


    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    model = model.to(device)

    if not args.evaluate_only:
        train_loader = get_dataloader(train, batch_size=128, shuffle=True)
        val_loader = get_dataloader(val, batch_size=128, shuffle=False)



        if vector_path is not None:
            loaded = init_embedding_with_pretrained(
                embedding=model.embedding_model.embedding_layers["conditions"],
                code_vocab=samples.input_processors["conditions"].code_vocab,
                pretrained_path=str(vector_path),
                embedding_dim=100,
            )
            print(f"Pretrained vectors loaded: {loaded}")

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
                    checkpoint_path,
                )
                print("  Saved best model")
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= patience:
                print("Early stopping")
                break    
    model.load_state_dict(
        torch.load(checkpoint_path, weights_only=True, map_location=device)
    )
    model.eval()

    if args.evaluate_only:
        evaluation_loader = get_dataloader(test, batch_size=128, shuffle=False)
        split_name = "Test"
    else:
        evaluation_loader = val_loader
        split_name = "Validation"

    print(f"Checkpoint: {checkpoint_path}")
    print(f"Embedding: {embedding_method}, seed: {seed}")
    y_true, y_prob = [], []

    with torch.no_grad():
        for batch in evaluation_loader:
            output = model(**batch)
            y_true.extend(output["y_true"].cpu().numpy().ravel())
            y_prob.extend(output["y_prob"].cpu().numpy().ravel())

    print(f"{split_name} AUROC:", round(roc_auc_score(y_true, y_prob), 4))
    print(f"{split_name} AUPRC:", round(average_precision_score(y_true, y_prob), 4))
if __name__ == "__main__":
    main()
