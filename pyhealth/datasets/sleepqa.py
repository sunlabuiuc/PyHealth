"""SleepQA dataset for extractive question answering on sleep health.

Contributors: Julio Reyes, Vikas Sharma (Georgia Tech, CSE6250 project)

Paper: Iva Bojic, Qi Chwen Ong, Megh Thakkar, Esha Kamran, Irving Yu Le Shua,
Jaime Rei Ern Pang, Jessica Chen, Vaaruni Nayak, Shafiq Joty, Josip Car.
"SleepQA: A Health Coaching Dataset on Sleep for Extractive Question
Answering." Proceedings of Machine Learning for Health (ML4H) 2022 Workshop.

Source: https://github.com/IvaBojic/SleepQA (MIT license).

The dataset holds 7,005 sleep-health passages (100 to 150 words each, from
medically reviewed web articles). 5,000 of them carry one human-written factoid
question and an answer span, released as a 4,000/500/500 train/dev/test split.
750 labels additionally have 5-way annotations (the original answer plus four
independent answers from other annotators).
"""

import csv
import json
import logging
import re
from pathlib import Path

import pandas as pd

from ..tasks import SleepQAExtractiveQA
from .base_dataset import BaseDataset

logger = logging.getLogger(__name__)

SPLITS: tuple[str, ...] = ("train", "dev", "test")
METADATA_FILENAME = "sleepqa_pyhealth.csv"
_METADATA_COLUMNS = [
    "passage_id",
    "split",
    "title",
    "question",
    "passage",
    "answer",
    "answer_start",
    "n_answer_occurrences",
    "reference_answers",
]


def _normalize_for_match(text: str) -> str:
    """Lowercases text and unifies quotes and whitespace for comparisons.

    Args:
        text: Any string.

    Returns:
        The normalized string.

    Examples:
        >>> _normalize_for_match("Alzheimer\u2019s  Disease")
        "alzheimer's disease"
    """
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    return " ".join(text.lower().split())


def _resolve_data_dir(root: str) -> Path:
    """Finds the folder that holds ``training/`` and ``agreement/``.

    Args:
        root: Either the ``data`` folder of the SleepQA repository or the
            repository folder itself.

    Returns:
        The folder that contains ``training/oracle``.

    Raises:
        FileNotFoundError: If neither location has ``training/oracle``.

    Examples:
        >>> _resolve_data_dir("/path/to/SleepQA/data")  # doctest: +SKIP
        PosixPath('/path/to/SleepQA/data')
    """
    base = Path(root)
    for candidate in (base, base / "data"):
        if (candidate / "training" / "oracle").is_dir():
            return candidate
    raise FileNotFoundError(
        f"Could not find 'training/oracle' under {root!r}. Pass the 'data' "
        "folder of https://github.com/IvaBojic/SleepQA as `root`."
    )


def _find_answer_start(passage: str, answer: str) -> tuple[int, int]:
    """Locates an answer span in a passage.

    Tries an exact match first and then a case-insensitive one. SleepQA only
    stores the answer text, so the first occurrence is used as the span start.

    Args:
        passage: Passage text.
        answer: Answer text.

    Returns:
        ``(start, n_occurrences)``; ``(-1, 0)`` if the answer is not found.

    Examples:
        >>> _find_answer_start("sleep 7 hours, then 7 more", "7")
        (6, 2)
    """
    if not answer:
        return -1, 0
    start = passage.find(answer)
    if start >= 0:
        return start, passage.count(answer)
    matches = list(re.finditer(re.escape(answer), passage, flags=re.IGNORECASE))
    if matches:
        return matches[0].start(), len(matches)
    return -1, 0


def _read_corpus(path: Path) -> dict[str, tuple[str, str]]:
    """Reads ``sleep-corpus.tsv`` (``id<TAB>text<TAB>title``, no header).

    Args:
        path: Path to the TSV file.

    Returns:
        Mapping from passage id to ``(text, title)``.

    Examples:
        >>> _read_corpus(Path("sleep-corpus.tsv"))  # doctest: +SKIP
        {'0': ('when thinking about sleep ...', 'smell and sleep: ...')}
    """
    corpus: dict[str, tuple[str, str]] = {}
    with open(path, "r", encoding="utf-8", newline="") as fin:
        for row in csv.reader(fin, delimiter="\t"):
            if len(row) >= 3:
                corpus[row[0].strip()] = (row[1], row[2])
    return corpus


def _read_agreement(path: Path) -> dict[str, list[tuple[str, bool]]]:
    """Reads ``labels_agreement.csv`` (``passage_id,answer,is_initial``).

    Args:
        path: Path to the CSV file (no header, UTF-8 with optional BOM).

    Returns:
        Mapping from passage id to a list of ``(answer, is_initial)``.

    Examples:
        >>> _read_agreement(Path("labels_agreement.csv"))  # doctest: +SKIP
        {'900': [('60 to 90%', True), ('60-90%', False)]}
    """
    agreement: dict[str, list[tuple[str, bool]]] = {}
    with open(path, "r", encoding="utf-8-sig", newline="") as fin:
        for row in csv.reader(fin):
            if len(row) >= 3:
                agreement.setdefault(row[0].strip(), []).append(
                    (row[1], row[2].strip().upper() == "TRUE")
                )
    return agreement


def build_sleepqa_metadata(root: str) -> pd.DataFrame:
    """Builds the flat table PyHealth loads from the raw SleepQA release.

    One row per labeled passage. The passage id is used as ``patient_id``
    because every labeled passage carries exactly one question. Passage text
    comes from ``sleep-corpus.tsv``; questions and answers come from the
    ``oracle`` JSON files of each split. When 5-way annotations exist for the
    passage, ``reference_answers`` lists the original answer first, followed by
    the other annotators' answers (duplicates removed).

    Args:
        root: The ``data`` folder of the SleepQA repository (or the repository
            folder itself).

    Returns:
        A DataFrame with the columns ``passage_id, split, title, question,
        passage, answer, answer_start, n_answer_occurrences,
        reference_answers`` (the last is a JSON-encoded list of strings).

    Raises:
        FileNotFoundError: If the corpus or an oracle split file is missing.

    Examples:
        >>> df = build_sleepqa_metadata("/path/to/SleepQA/data")  # doctest: +SKIP
        >>> df.columns.tolist()[:3]  # doctest: +SKIP
        ['passage_id', 'split', 'title']
    """
    data_dir = _resolve_data_dir(root)
    corpus_path = data_dir / "training" / "sleep-corpus.tsv"
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Missing corpus file: {corpus_path}")
    corpus = _read_corpus(corpus_path)

    agreement_path = data_dir / "agreement" / "labels_agreement.csv"
    agreement = _read_agreement(agreement_path) if agreement_path.is_file() else {}
    if not agreement:
        logger.warning("No 5-way annotations found at %s", agreement_path)

    rows: list[dict[str, str]] = []
    for split in SPLITS:
        split_path = data_dir / "training" / "oracle" / f"sleep-{split}.json"
        if not split_path.is_file():
            raise FileNotFoundError(f"Missing split file: {split_path}")
        with open(split_path, "r", encoding="utf-8") as fin:
            examples = json.load(fin)
        for example in examples:
            answers = example.get("answers") or []
            ctxs = example.get("ctxs") or []
            if not answers or not ctxs:
                logger.warning("Skipping malformed example: %s", example)
                continue
            passage_id = str(ctxs[0]["id"]).split(":")[-1]
            if passage_id in corpus:
                passage, title = corpus[passage_id]
            else:
                passage, title = ctxs[0]["text"], ctxs[0].get("title", "")
            answer = answers[0]
            start, n_occ = _find_answer_start(passage, answer)

            references = [answer]
            seen = {_normalize_for_match(answer)}
            for alt, is_initial in agreement.get(passage_id, []):
                key = _normalize_for_match(alt)
                if not is_initial and key and key not in seen:
                    seen.add(key)
                    references.append(alt)

            rows.append(
                {
                    "passage_id": passage_id,
                    "split": split,
                    "title": title,
                    "question": example["question"],
                    "passage": passage,
                    "answer": answer,
                    "answer_start": str(start),
                    "n_answer_occurrences": str(n_occ),
                    "reference_answers": json.dumps(references, ensure_ascii=False),
                }
            )
    return pd.DataFrame(rows, columns=_METADATA_COLUMNS)


class SleepQADataset(BaseDataset):
    """SleepQA: a sleep-health question answering dataset for health coaching.

    Every labeled passage is one "patient" holding a single ``sleepqa`` event
    with the question, the passage, the answer span and any additional human
    answers. Source: https://github.com/IvaBojic/SleepQA (Bojic et al., ML4H
    2022 Workshop).

    Getting the data:
        - ``git clone https://github.com/IvaBojic/SleepQA``
        - ``root``: the repository's ``data`` folder, which contains
          ``training/`` (corpus and ``oracle/sleep-{train,dev,test}.json``) and
          ``agreement/labels_agreement.csv``. The repository folder itself also
          works.
        - On first use a flat table ``sleepqa_pyhealth.csv`` is written into
          ``root`` and loaded through the usual PyHealth pipeline.

    Args:
        root: Path to the SleepQA ``data`` folder.
        dataset_name: Name of the dataset. Defaults to ``"sleepqa"``.
        config_path: Path to a YAML config. Defaults to the bundled one.
        cache_dir: Directory for PyHealth caches.
        num_workers: Number of worker processes.
        dev: If True, load a small subset of the patients.

    Attributes:
        root: Root directory of the raw data.
        dataset_name: Name of the dataset.
        config_path: Path to the configuration file.

    Examples:
        >>> from pyhealth.datasets import SleepQADataset
        >>> from pyhealth.tasks import SleepQAExtractiveQA
        >>> dataset = SleepQADataset(root="/path/to/SleepQA/data")  # doctest: +SKIP
        >>> dataset.stats()  # doctest: +SKIP
        >>> task = SleepQAExtractiveQA(splits=("test",))  # doctest: +SKIP
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
        >>> samples[0]["question"]  # doctest: +SKIP
    """

    def __init__(
        self,
        root: str,
        dataset_name: str | None = None,
        config_path: str | None = None,
        cache_dir: str | None = None,
        num_workers: int = 1,
        dev: bool = False,
    ) -> None:
        data_dir = _resolve_data_dir(root)
        metadata = build_sleepqa_metadata(str(data_dir))
        if metadata.empty:
            raise ValueError(f"No labeled SleepQA examples were found in {root!r}.")
        metadata.to_csv(data_dir / METADATA_FILENAME, index=False)

        if config_path is None:
            logger.info("No config path provided, using default config")
            config_path = Path(__file__).parent / "configs" / "sleepqa.yaml"
        super().__init__(
            root=str(data_dir),
            tables=["sleepqa"],
            dataset_name=dataset_name or "sleepqa",
            config_path=str(config_path),
            cache_dir=cache_dir,
            num_workers=num_workers,
            dev=dev,
        )

    @property
    def default_task(self) -> SleepQAExtractiveQA:
        """Returns the default task: extractive QA on the full passage.

        Returns:
            A :class:`~pyhealth.tasks.SleepQAExtractiveQA` instance.

        Examples:
            >>> dataset = SleepQADataset(root="/path/to/data")  # doctest: +SKIP
            >>> dataset.default_task.task_name  # doctest: +SKIP
            'SleepQAExtractiveQA'
        """
        return SleepQAExtractiveQA()
