# Zhaojie Chai (ZhaojieC)
"""One synthetic OMOP pass. Run python -m examples.subgroup_keyed."""

from datetime import timedelta

import torch

from examples.subgroup_demo import START, SyntheticPatient
from pyhealth.benchmarks.base import Result
from pyhealth.benchmarks.model import summarize
from pyhealth.benchmarks.subgroup_events import subgroup_row
from pyhealth.benchmarks.subgroup_keyed import keyed_run
from pyhealth.benchmarks.subgroup_result import with_sex_auroc_gap
from pyhealth.tasks import ReadmissionPredictionOMOP
from pyhealth.trainer import Trainer


def fixture():
    """Create independent visit keys and synthetic scores, never model sex."""
    rows, lookup, by_visit = [], {}, {10: [], 20: []}
    task = ReadmissionPredictionOMOP()
    for i, scores in enumerate([(0.9, 0.7), (0.8, 0.6), (0.4, 0.1), (0.5, 0.2)]):
        patient = SyntheticPatient(f"toy-{i}")
        patient.add(
            "person",
            year_of_birth=1970,
            month_of_birth=1,
            day_of_birth=1,
            gender_concept_id=11 + i // 2,
        )
        for visit, day in [(10, 0), (20, 4), (30, 40)]:
            start = START + timedelta(days=day)
            fields = {"visit_occurrence_id": visit}
            patient.add(
                "visit_occurrence",
                start,
                **fields,
                visit_end_datetime=str(start + timedelta(days=1)),
            )
            for stem, suffix in [
                ("condition", "occurrence"),
                ("procedure", "occurrence"),
                ("drug", "exposure"),
            ]:
                patient.add(
                    f"{stem}_{suffix}", start, **fields, **{stem + "_concept_id": 1}
                )
        person = patient.build()
        for sample in task(person):
            visit = sample["visit_id"]
            attrs, _ = subgroup_row(
                person,
                sample,
                "ReadmissionPredictionOMOP",
                available=lambda event, field: START,
                categories={
                    ("person", "gender_concept_id", "11"): "A",
                    ("person", "gender_concept_id", "12"): "B",
                },
            )
            label = sample["readmission"]
            rows.append(dict(attrs, label=label))
            # Synthetic handles, unique before batching. No group in the model.
            token = 100 * (i + 1) + visit
            lookup[token] = {k: attrs[k] for k in ("patient_id", "stay_id", "as_of")}
            by_visit[visit].append((scores[visit == 20], label, token))

    batches, trace = [], []
    for records in by_visit.values():
        # Trusted CPU reference for the model's documented descending gather.
        # Scores are unique within each toy batch.
        trace.extend(lookup[t] for _, _, t in sorted(records, reverse=True))
        x, y, token = zip(*reversed(records))
        batches.append(
            {
                "x": torch.tensor(x, dtype=torch.float64),
                "y": torch.tensor(y, dtype=torch.float64),
                "token": torch.tensor(token),
            }
        )
    return rows, lookup, batches, trace


class Toy(torch.nn.Module):
    """Sort the scalar scores and carry labels and handles through that gather."""

    mode = "binary"

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x, y, token):
        self.calls += 1
        order = torch.argsort(x, descending=True)
        return {
            "y_true": y[order],
            "y_prob": x[order],
            "token": token[order],
            "loss": torch.nn.functional.binary_cross_entropy(x, y),
        }


class Capture(Trainer):
    """Example only. Let Trainer.evaluate compute its usual global scores."""

    def inference(self, dataloader):
        y, p, loss, extra = super().inference(dataloader, additional_outputs=["token"])
        self.outputs = y.copy(), p.copy(), extra["token"]
        return y, p, loss


def evaluate(model):
    """Return the global result and ephemeral data from the same evaluation."""
    rows, lookup, batches, trace = fixture()
    trainer = Capture(model, device="cpu", enable_logging=False, metrics=["roc_auc"])
    scores = trainer.evaluate(batches)
    base = Result("success", summarize([scores]), {"seeds": {"7": {"metrics": scores}}})
    y, p, tokens = trainer.outputs
    if tokens.ndim != 1 or tokens.dtype.name != "int64":
        raise ValueError("Expected scalar integer handles")
    run = keyed_run(
        rows[::-1],
        [lookup[t] for t in tokens],
        y,
        p,
        expected_keys=trace,
        seed=7,
        threshold=0.5,
    )
    return base, run


def extend(base, run, minimum=2):
    """Apply the existing paired metric policy to the collected run."""
    return with_sex_auroc_gap(
        base, [run], groups=("A", "B"), min_patients_per_class=minimum, max_unknown=0
    )


if __name__ == "__main__":
    print(extend(*evaluate(Toy())).metrics)
