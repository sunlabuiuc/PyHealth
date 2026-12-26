"""Novel-class variants of classification tasks, for outlier detection with a class the model has never seen.

A model used for outlier detection must not see the class it will be tested on. In these tasks every sample of the novel class gets the patient id
``"novel:<id>"`` and every other sample ``"known:<id>"``, so the novel class can be held out by its prefix::

    samples = dataset.set_task(COVID19CXRClassificationNovelViralPneumonia())
    novel = samples.subset([i for i, s in enumerate(samples) if s["patient_id"].startswith("novel:")])
    known = samples.subset([i for i, s in enumerate(samples) if s["patient_id"].startswith("known:")])

Split ``known`` by patient into training, validation and calibration data, train the model on it, and use ``novel`` as the outliers, for example with
:class:`~pyhealth.calib.outlier.ConformalOutlierDetector`.

The label of a novel sample is never used by an outlier detector, but a label processor fitted on the training
patients would reject a class it has not seen, so a novel sample carries a placeholder label (the first other class).

With ``label_scheme="climb5"`` ISIC 2019 merges AK and SCC into AKIEC and BKL, DF and VASC into OTHER, so only the MEL, NV and BCC
tasks accept that option; the others raise ``ValueError``.

One task class per (dataset, novel class) is defined, named ``<Task>Novel<Class>``, so that each leave-one-class-out
scenario is a distinct cell of a suite: ``COVID19CXRClassificationNovelViralPneumonia``,
``ISIC2019ClassificationNovelMEL``, ``EEGEventsTUEVNovelGPED``, and so on (see ``NOVELTY_TASKS``).
"""

from __future__ import annotations

import re

from .covid19_cxr_classification import COVID19CXRClassification
from .isic2019_classification import ISIC2019Classification
from .temple_university_EEG_tasks import EEGEventsTUEV

__all__ = ["NOVELTY_TASKS", "NoveltyMixin"]

COVID_CLASSES = tuple((name, name) for name in ("COVID", "Lung Opacity", "Normal", "Viral Pneumonia"))
ISIC_CLASSES = tuple((name, name) for name in ("MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"))
TUEV_CLASSES = (("SPSW", 0), ("GPED", 1), ("PLED", 2), ("EYEM", 3), ("ARTF", 4), ("BCKG", 5))


class NoveltyMixin:
    """Mark the samples of one class as novel through their patient id (see the module description).

    Class attributes set by the generated subclasses: ``label_key``, ``novel_label`` and ``placeholder_label``.

    Examples:
        >>> class Base:
        ...     def __call__(self, patient):
        ...         return [{"patient_id": patient, "disease": "A"}, {"patient_id": patient, "disease": "B"}]
        >>> class Task(NoveltyMixin, Base):
        ...     label_key, novel_label, placeholder_label = "disease", "B", "A"
        >>> [(s["patient_id"], s["disease"]) for s in Task()("p1")]
        [('known:p1', 'A'), ('novel:p1', 'A')]
    """

    label_key: str
    novel_label: object
    placeholder_label: object

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        schema = getattr(self, "output_schema", {}).get(getattr(self, "label_key", None))
        labels = schema[1].get("labels") if isinstance(schema, tuple) else None
        if labels is not None and self.novel_label not in labels:
            # e.g. ISIC with label_scheme="climb5", which merges AK into AKIEC: no
            # sample would carry the held-out label, so nothing would be marked novel
            raise ValueError(
                f"{type(self).__name__}: {self.novel_label!r} is not a label under these "
                f"settings (labels: {list(labels)})"
            )

    def __call__(self, patient):
        samples = []
        for sample in super().__call__(patient):
            sample = dict(sample)
            novel = sample[self.label_key] == self.novel_label
            sample["patient_id"] = ("novel:" if novel else "known:") + str(sample["patient_id"])
            if novel:
                sample[self.label_key] = self.placeholder_label
            samples.append(sample)
        return samples


def _token(text: str) -> str:
    return "".join(word[:1].upper() + word[1:] for word in re.split(r"[^A-Za-z0-9]+", text))


def _build(base, label_key, classes):
    """One task class per class: ``classes`` is a sequence of (name, label value)."""
    made = []
    for display, novel in classes:
        placeholder = next(value for _, value in classes if value != novel)
        name = f"{base.__name__}Novel{_token(display)}"
        made.append(
            type(
                name,
                (NoveltyMixin, base),
                {
                    "task_name": name,
                    "label_key": label_key,
                    "novel_label": novel,
                    "placeholder_label": placeholder,
                    "__module__": __name__,
                    "__doc__": f"{base.__name__} with the class {display!r} held out as novel (see the module description).",
                },
            )
        )
    return made


NOVELTY_TASKS = tuple(
    _build(COVID19CXRClassification, "disease", COVID_CLASSES)
    + _build(ISIC2019Classification, "diagnosis", ISIC_CLASSES)
    + _build(EEGEventsTUEV, "label", TUEV_CLASSES)
)
globals().update({task.__name__: task for task in NOVELTY_TASKS})
