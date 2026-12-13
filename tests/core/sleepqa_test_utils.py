"""Synthetic SleepQA fixtures shared by the SleepQA dataset and task tests.

Contributors: Julio Reyes, Vikas Sharma (Georgia Tech, CSE6250 project)
"""

import csv
import json
from pathlib import Path

PASSAGES: dict[str, dict[str, str]] = {
    "0": {
        "title": "smell and sleep",
        "text": (
            "adults need seven to nine hours of sleep each night. a dark and "
            "quiet room helps people fall asleep faster and stay asleep. "
            "caffeine can disrupt sleep even when taken six hours before bed. "
            "most adults should stop drinking coffee by early afternoon."
        ),
    },
    "1": {
        "title": "melatonin basics",
        "text": (
            "melatonin is a hormone that signals that it's time to sleep. "
            "supplements are usually taken between 30 minutes and two hours "
            "before bedtime. talk to a doctor before taking melatonin every "
            "day because long term effects are still being studied."
        ),
    },
    "2": {
        "title": "teen sleep",
        "text": (
            "teenagers need between eight and ten hours of sleep. school start "
            "times that are too early make it hard to get enough rest. "
            "teenagers also need 7 hours of sleep at an absolute minimum and "
            "7 hours is too little for most of them."
        ),
    },
    "3": {
        "title": "napping",
        "text": (
            "a short nap of about twenty minutes can improve alertness. "
            "longer naps may leave people groggy and can disturb nighttime sleep."
        ),
    },
    "4": {
        "title": "unlabeled passage",
        "text": "this passage has no question attached to it in the fixture.",
    },
    "5": {
        "title": "alzheimer's and sleep",
        "text": (
            "poor sleep is linked to dementia and alzheimer's disease. "
            "researchers are studying why sleep loss may raise the risk."
        ),
    },
}

# (split, passage id, question, answer)
LABELS: list[tuple] = [
    ("train", "0", "how many hours of sleep do adults need?", "seven to nine hours"),
    ("train", "1", "what does melatonin signal?", "that it's time to sleep"),
    ("dev", "2", "how many hours do teenagers need at minimum?", "7 hours"),
    ("test", "3", "how long is a helpful nap?", "about twenty minutes"),
    ("test", "5", "what is sleep linked to?", "dementia and alzheimer's disease"),
]

# passage id -> answers from the five annotators (first is the initial one);
# includes a typographic apostrophe and a different case on purpose.
AGREEMENT: dict[str, list[str]] = {
    "1": [
        "That it\u2019s time to sleep",
        "time to sleep",
        "it's time to sleep",
        "that it's time to sleep",
        "a hormone",
    ],
    "5": [
        "dementia and Alzheimer\u2019s disease",
        "dementia",
        "alzheimer's",
        "dementia and alzheimer's",
        "sleep loss",
    ],
}
ORPHAN_AGREEMENT_ID = "999"  # not a labeled passage; must be ignored


def make_sleepqa_root(base: Path, with_agreement: bool = True) -> Path:
    """Writes a tiny SleepQA-like ``data`` folder and returns its path.

    Args:
        base: Existing (temporary) directory to create the folder in.
        with_agreement: Whether to write ``agreement/labels_agreement.csv``.

    Returns:
        The ``data`` folder to pass as ``root``.

    Examples:
        >>> import tempfile
        >>> root = make_sleepqa_root(Path(tempfile.mkdtemp()))
        >>> (root / "training" / "sleep-corpus.tsv").is_file()
        True
    """
    data = Path(base) / "data"
    (data / "training" / "oracle").mkdir(parents=True)
    (data / "agreement").mkdir(parents=True)

    with open(
        data / "training" / "sleep-corpus.tsv", "w", encoding="utf-8", newline=""
    ) as fout:
        writer = csv.writer(fout, delimiter="\t")
        for pid, p in PASSAGES.items():
            writer.writerow([pid, p["text"], p["title"]])

    for split in ("train", "dev", "test"):
        examples = []
        for sp, pid, question, answer in LABELS:
            if sp != split:
                continue
            examples.append(
                {
                    "question": question,
                    "answers": [answer],
                    "ctxs": [
                        {
                            "id": f"sleep:{pid}",
                            "title": PASSAGES[pid]["title"],
                            "text": PASSAGES[pid]["text"],
                            "score": "1.0",
                            "has_answer": True,
                        }
                    ],
                }
            )
        with open(
            data / "training" / "oracle" / f"sleep-{split}.json", "w", encoding="utf-8"
        ) as fout:
            json.dump(examples, fout)

    if with_agreement:
        with open(
            data / "agreement" / "labels_agreement.csv",
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as fout:
            writer = csv.writer(fout)
            for pid, answers in AGREEMENT.items():
                for i, ans in enumerate(answers):
                    writer.writerow([pid, ans, "TRUE" if i == 0 else "FALSE"])
            writer.writerow([ORPHAN_AGREEMENT_ID, "orphan", "TRUE"])
    return data
