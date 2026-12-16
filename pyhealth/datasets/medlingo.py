# Contributor: Jiayin Liu (NetID: jiayin6)
# Paper: Diagnosing our datasets: How does my language model learn clinical
#   information? (Jia, Sontag and Agrawal, CHIL 2025)
# Paper link: https://arxiv.org/abs/2505.15024
# Description: Loader for MedLingo, 100 clinical jargon terms mined from
#   MIMIC-IV discharge notes, each asked as a cloze question with a minimal
#   clinical sentence.

"""MedLingo clinical jargon dataset."""

import logging
from pathlib import Path

import pandas as pd

from ..tasks import ClinicalJargonExpansion
from ..tasks.clinical_jargon_expansion import parse_medlingo_question
from .base_dataset import BaseDataset
from .configs.config import load_yaml_config

logger = logging.getLogger(__name__)

MEDLINGO_COLUMNS = ("word1", "word2", "question", "answer")
MEDLINGO_SOURCE = "https://github.com/Flora-jia-jfr/diagnosing_our_datasets"


def check_medlingo_file(path: str | Path) -> pd.DataFrame:
    """Reads a MedLingo CSV and checks it before loading.

    Args:
        path: Path to MedLingo's ``questions.csv``.

    Returns:
        The file's rows as strings, with surrounding whitespace removed.

    Raises:
        FileNotFoundError: The file does not exist.
        ValueError: The file has no rows, misses one of ``word1``,
            ``word2``, ``question`` and ``answer``, has an empty field, has
            a question that does not follow MedLingo's template, or repeats
            a term.

    Examples:
        >>> from pyhealth.datasets.medlingo import check_medlingo_file
        >>> table = check_medlingo_file("/data/medlingo/questions.csv")
        ... # doctest: +SKIP
        >>> len(table)  # doctest: +SKIP
        100
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"No MedLingo file at {path}. Download datasets/MedLingo/"
            f"questions.csv from {MEDLINGO_SOURCE} and pass its folder as root."
        )
    table = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = [column for column in MEDLINGO_COLUMNS if column not in table.columns]
    if missing:
        raise ValueError(
            f"{path} is missing columns {missing}; it has {list(table.columns)}"
        )
    if table.empty:
        raise ValueError(f"{path} has no rows")
    table = table[list(MEDLINGO_COLUMNS)].apply(lambda column: column.str.strip())
    for row_number, row in enumerate(table.itertuples(index=False), start=1):
        empty = [name for name, value in zip(MEDLINGO_COLUMNS, row) if not value]
        if empty:
            raise ValueError(f"{path} row {row_number} has empty fields {empty}")
        parsed = parse_medlingo_question(row.question)
        if parsed is None:
            raise ValueError(
                f"{path} row {row_number} question does not follow the "
                f"MedLingo template: {row.question!r}"
            )
        if parsed.term != row.word1:
            raise ValueError(
                f"{path} row {row_number} asks about {parsed.term!r} but its "
                f"word1 is {row.word1!r}"
            )
    repeated = table["word1"][table["word1"].duplicated()].tolist()
    if repeated:
        raise ValueError(f"{path} repeats terms {sorted(set(repeated))}")
    return table


class MedLingoDataset(BaseDataset):
    """MedLingo: clinical jargon in minimal context (Jia et al., 2025).

    `MedLingo <https://github.com/Flora-jia-jfr/diagnosing_our_datasets>`_
    was built for `Diagnosing our datasets
    <https://arxiv.org/abs/2505.15024>`_ (Jia, Sontag and Agrawal, CHIL
    2025). It has 100 abbreviations and shorthand terms mined from MIMIC-IV
    discharge notes. Each comes with a one-shot cloze question that gives
    only a short clinical sentence, so the context does not give the answer
    away.

    Each row of ``questions.csv`` becomes one record with event type
    ``medlingo`` and the attributes ``word1`` (the term), ``word2`` (its
    expansion), ``question`` and ``answer`` (the reference answer, which may
    join alternatives with ``" or "``). The file has no patient column, so
    each row's 0-based position is its ``patient_id``.

    Getting the data:
        - Source: https://github.com/Flora-jia-jfr/diagnosing_our_datasets
        - Access: public; no MIMIC credentialing is needed.
        - File: ``datasets/MedLingo/questions.csv``.
        - ``root``: the folder that holds ``questions.csv``.

    The source repository has no license, so PyHealth does not bundle or
    download the file.

    Args:
        root: Folder that holds ``questions.csv``.
        dataset_name: Name of the dataset. Defaults to ``"medlingo"``.
        config_path: YAML config. Defaults to the bundled ``medlingo.yaml``.
        cache_dir: Cache directory passed to :class:`BaseDataset`.
        num_workers: Number of worker processes for :meth:`set_task`.
        dev: Whether to load a small subset for development.

    Raises:
        FileNotFoundError: ``questions.csv`` is missing.
        ValueError: The file fails :func:`check_medlingo_file`.

    Examples:
        >>> from pyhealth.datasets import MedLingoDataset
        >>> from pyhealth.tasks import ClinicalJargonExpansion
        >>> dataset = MedLingoDataset(root="/data/medlingo")  # doctest: +SKIP
        >>> samples = dataset.set_task(ClinicalJargonExpansion())
        ... # doctest: +SKIP
        >>> samples[0]["term"], samples[0]["answer"]  # doctest: +SKIP
        ('PRN', 'as needed')
    """

    def __init__(
        self,
        root: str,
        dataset_name: str | None = None,
        config_path: str | None = None,
        cache_dir: str | Path | None = None,
        num_workers: int = 1,
        dev: bool = False,
    ) -> None:
        if config_path is None:
            config_path = str(Path(__file__).parent / "configs" / "medlingo.yaml")
            logger.info("No config path provided, using %s", config_path)
        table_config = load_yaml_config(config_path).tables.get("medlingo")
        if table_config is None:
            raise ValueError(f"{config_path} must define a 'medlingo' table")
        table = check_medlingo_file(Path(root) / table_config.file_path)
        logger.info("MedLingo file has %d terms", len(table))
        super().__init__(
            root=root,
            tables=["medlingo"],
            dataset_name=dataset_name or "medlingo",
            config_path=config_path,
            cache_dir=cache_dir,
            num_workers=num_workers,
            dev=dev,
        )

    @property
    def default_task(self) -> ClinicalJargonExpansion:
        """The paper's setup: one shot, with the clinical sentence.

        Returns:
            ``ClinicalJargonExpansion(shots=1, context="sentence")``.

        Examples:
            >>> from pyhealth.datasets import MedLingoDataset
            >>> MedLingoDataset("/data/medlingo").default_task.context
            ... # doctest: +SKIP
            'sentence'
        """
        return ClinicalJargonExpansion(shots=1, context="sentence")
