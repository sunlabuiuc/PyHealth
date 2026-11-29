"""SleepQA passages and question-answer labels."""

import csv
import json
import logging
from pathlib import Path
from typing import Optional

from ..tasks import SleepQAExtractiveQA
from .base_dataset import BaseDataset

logger = logging.getLogger(__name__)

COLUMNS = ["patient_id", "question", "passage", "answer", "split"]


def write_sleepqa_csv(
    oracle_dir: str,
    csv_path: str,
    train_limit: Optional[int] = None,
    dev_limit: Optional[int] = None,
    test_limit: Optional[int] = None,
) -> int:
    """Build sleepqa.csv from the released oracle JSON files.

    Each JSON row has a question, one answer, and one passage. The passage
    already contains the answer. Returns how many rows were written.

    >>> import json
    >>> import tempfile
    >>> from pathlib import Path
    >>> from pyhealth.datasets import write_sleepqa_csv
    >>> folder = Path(tempfile.mkdtemp())
    >>> row = {
    ...     "question": "what helps?",
    ...     "answers": ["warm milk"],
    ...     "ctxs": [{"text": "warm milk helps"}],
    ... }
    >>> names = ("sleep-train.json", "sleep-dev.json", "sleep-test.json")
    >>> for name in names:
    ...     _ = (folder / name).write_text(json.dumps([row]))
    >>> write_sleepqa_csv(
    ...     str(folder),
    ...     str(folder / "sleepqa.csv"),
    ...     train_limit=1,
    ...     dev_limit=1,
    ...     test_limit=1,
    ... )
    3
    """
    limits = {"train": train_limit, "dev": dev_limit, "test": test_limit}
    files = {
        "train": "sleep-train.json",
        "dev": "sleep-dev.json",
        "test": "sleep-test.json",
    }
    rows = []
    root = Path(oracle_dir)
    for split, filename in files.items():
        path = root / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}")
        with path.open() as handle:
            examples = json.load(handle)
        kept = 0
        limit = limits[split]
        for example in examples:
            if limit is not None and kept >= limit:
                break
            answers = example.get("answers") or []
            passages = example.get("ctxs") or []
            if not answers or not passages:
                continue
            answer = str(answers[0]).replace("\n", " ").strip()
            question = str(example.get("question") or "")
            question = question.replace("\n", " ").strip()
            passage = str(passages[0].get("text") or "")
            passage = passage.replace("\n", " ").strip()
            if not question or not answer or answer not in passage:
                continue
            rows.append(
                {
                    "patient_id": f"{split}-{kept}",
                    "question": question,
                    "passage": passage,
                    "answer": answer,
                    "split": split,
                }
            )
            kept += 1
    if not rows:
        raise ValueError(f"No SleepQA rows found in {oracle_dir}")
    out = Path(csv_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Wrote %s SleepQA rows to %s", len(rows), out)
    return len(rows)


class SleepQADataset(BaseDataset):
    """Sleep health questions with the passage that contains the answer.

    ``root`` is the folder that contains sleepqa.csv. Build that file with
    ``write_sleepqa_csv`` from https://github.com/IvaBojic/SleepQA.
    The paper's 750 five-answer questions measure annotator agreement.
    This loader uses the one answer in the train, dev, and test files.

    >>> from pyhealth.datasets import SleepQADataset
    >>> dataset = SleepQADataset(root="data")  # doctest: +SKIP
    >>> samples = dataset.set_task()  # doctest: +SKIP
    """

    def __init__(
        self,
        root: str,
        dataset_name: Optional[str] = None,
        config_path: Optional[str] = None,
        cache_dir=None,
        num_workers: int = 1,
        dev: bool = False,
    ) -> None:
        csv_path = Path(root) / "sleepqa.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Expected {csv_path}. Call write_sleepqa_csv() first."
            )
        if config_path is None:
            config_path = Path(__file__).parent / "configs" / "sleepqa.yaml"
        super().__init__(
            root=root,
            tables=["sleepqa"],
            dataset_name=dataset_name or "sleepqa",
            config_path=str(config_path),
            cache_dir=cache_dir,
            num_workers=num_workers,
            dev=dev,
        )

    @property
    def default_task(self) -> SleepQAExtractiveQA:
        """The extractive question-answering task for this dataset."""
        return SleepQAExtractiveQA()
