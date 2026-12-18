"""Evaluate cosine LOINC retrieval on synthetic laboratory descriptions.

Tu et al. (2022), https://proceedings.mlr.press/v193/tu22a.html, used
cosine similarity and top-k accuracy to evaluate retrieval. This example fits
TF-IDF on catalog text only and evaluates two query formats on the same
synthetic source descriptions, with word and character vectorizer settings.
The catalog IDs are synthetic placeholders. No patient data is used.

On the bundled fixture, adding specimen changes top-1 from 9/16 to
16/16 with word unigrams and from 7/16 to 16/16 with character n-grams.
Top-3 and top-5 are 16/16 in all conditions. The fixture deliberately
contains analyte pairs distinguished by specimen, so these counts
describe the synthetic example and cannot estimate clinical accuracy.
"""

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import LOINCRetriever

CATALOG = (
    "Glucose serum",
    "Glucose urine",
    "Sodium serum",
    "Sodium urine",
    "Potassium serum",
    "Potassium urine",
    "Creatinine serum",
    "Creatinine urine",
    "Hemoglobin blood",
    "Hemoglobin urine",
    "Albumin serum",
    "Albumin urine",
)

# Each tuple is a synthetic local test name, specimen field, and catalog row.
QUERIES = (
    ("Glucose quantitative", "serum", 0),
    ("Glucose screen", "urine", 1),
    ("GLUC glucose", "urine", 1),
    ("Sodium level", "serum", 2),
    ("Sodium concentration", "urine", 3),
    ("Potassium level", "serum", 4),
    ("K Potass potassium", "urine", 5),
    ("Potassium random", "urine", 5),
    ("Creatinine assay", "serum", 6),
    ("Creatinine random", "urine", 7),
    ("Hemoglobin total", "blood", 8),
    ("Hemo globin hemoglobin", "blood", 8),
    ("Hemoglobin screen", "urine", 9),
    ("Albumin quantitative", "serum", 10),
    ("Albumin random", "urine", 11),
    ("Albumin", "urine", 11),
)


def _evaluate(
    vectorizer: TfidfVectorizer, candidates: torch.Tensor, include_specimen: bool
) -> torch.Tensor:
    """Return ordered candidate indices for each query."""
    text = [
        f"{name} {specimen}" if include_specimen else name
        for name, specimen, _ in QUERIES
    ]
    vectors = vectorizer.transform(text).toarray()
    dataset = create_sample_dataset(
        samples=[
            {"patient_id": f"synthetic-{i}", "source_embedding": vector}
            for i, vector in enumerate(vectors.tolist())
        ],
        input_schema={"source_embedding": "tensor"},
        output_schema={},
    )
    model = LOINCRetriever(candidates, dataset=dataset).eval()
    with torch.inference_mode():
        return torch.cat(
            [
                model(source_embedding=batch["source_embedding"])["ranking"]
                for batch in get_dataloader(dataset, batch_size=8, shuffle=False)
            ]
        )


def main() -> None:
    """Run the paired experiment and display the resulting top-k accuracies."""
    labels = torch.tensor([label for _, _, label in QUERIES])
    print(f"{len(QUERIES)} synthetic queries, {len(CATALOG)} catalog candidates")
    for analyzer, ngram_range in (("word", (1, 1)), ("char_wb", (2, 4))):
        vectorizer = TfidfVectorizer(
            analyzer=analyzer, ngram_range=ngram_range, dtype=np.float32
        )
        candidates = torch.from_numpy(vectorizer.fit_transform(CATALOG).toarray())
        for include_specimen in (False, True):
            ranking = _evaluate(vectorizer, candidates, include_specimen)
            hits = ranking == labels[:, None]
            metrics = [
                f"top-{k}: {int(hits[:, :k].any(dim=1).sum())}/{len(labels)}"
                for k in (1, 3, 5)
            ]
            fields = "name + specimen" if include_specimen else "name only"
            print(f"{analyzer:7s} | {fields:15s} | " + " | ".join(metrics))
            if analyzer == "word":
                print(f"  Glucose quantitative -> {CATALOG[ranking[0, 0].item()]}")


if __name__ == "__main__":
    main()
