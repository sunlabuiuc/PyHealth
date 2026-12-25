"""Conformal language modeling on a toy generator: prediction sets that hold an acceptable answer.

Replace ``sample_answers`` by calls to a language model and ``is_acceptable`` by a
task's own check (for reports, a similarity to the reference above a cut).

Run: python examples/conformal_language_modeling_example.py
"""

import numpy as np

from pyhealth.calib.generation import (
    ConformalLanguageModeling,
    GenerationRecord,
    rouge_l,
)

ANSWERS = ["no acute finding", "small pleural effusion", "cardiomegaly"]


def sample_answers(rng, truth, k=8):
    """``k`` sampled answers with a quality score; the right one tends to score higher."""
    answers = [truth if rng.random() < 0.4 else str(rng.choice(ANSWERS)) for _ in range(k)]
    quality = [float(rng.uniform(0.4, 1.0) if a == truth else rng.uniform(0.0, 0.7)) for a in answers]
    return answers, quality


def record(rng):
    truth = str(rng.choice(ANSWERS))
    answers, quality = sample_answers(rng, truth)

    def is_acceptable(answer):
        return answer == truth

    return GenerationRecord.from_samples(answers, quality, similarity=rouge_l, admissible=is_acceptable)


def main():
    rng = np.random.default_rng(0)
    calibration, test = [record(rng) for _ in range(600)], [record(rng) for _ in range(400)]
    method = ConformalLanguageModeling(alpha=0.2, delta=0.1)
    method.calibrate(calibration)
    predictions = [method.predict(r) for r in test]
    missed = np.mean([not r.admissible[p["indices"]].any() for r, p in zip(test, predictions)])
    size = np.mean([len(p["indices"]) for p in predictions])
    print(f"missed {missed:.3f} (target at most 0.2), mean set size {size:.2f}, abstained {method.abstained}")


if __name__ == "__main__":
    main()
