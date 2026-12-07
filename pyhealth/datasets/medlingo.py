# Contributor: Angel Martinez Romero (angel12@illinois.edu)
# Paper: Diagnosing our datasets: How does my language model learn clinical
#   information? (Jia, Sontag and Agrawal, CHIL 2025)
# Paper link: https://arxiv.org/abs/2505.15024
# Description: Loader for MedLingo, 100 clinical jargon terms mined from
#   MIMIC-IV discharge notes, each with a minimal-context cloze question.

"""MedLingo clinical jargon dataset."""

import csv
import logging
from pathlib import Path

from ..tasks import ClinicalJargonExpansion
from ..tasks.clinical_jargon_expansion import DEMONSTRATION_WITH_CONTEXT
from .base_dataset import BaseDataset
from .configs.config import load_yaml_config

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ("word1", "word2", "question", "answer")
MEDLINGO_REPOSITORY = "https://github.com/Flora-jia-jfr/diagnosing_our_datasets"


def validate_medlingo_csv(path: Path) -> int:
    """Checks that a MedLingo CSV is complete before it is loaded.

    Called by :class:`MedLingoDataset` before :class:`BaseDataset` reads the
    file, so problems surface as clear errors instead of empty samples.

    Args:
        path: Path to ``questions.csv``.

    Returns:
        The number of data rows in the file.

    Raises:
        FileNotFoundError: The file does not exist.
        ValueError: A required column is missing, a field is empty, a
            question does not start with the paper's demonstration, or two
            rows repeat the same term and question.

    Examples:
        >>> from pathlib import Path
        >>> from pyhealth.datasets.medlingo import validate_medlingo_csv
        >>> validate_medlingo_csv(Path("/data/medlingo/questions.csv"))
        ... # doctest: +SKIP
        100
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"MedLingo file not found at {path}. Download "
            f"datasets/MedLingo/questions.csv from {MEDLINGO_REPOSITORY} "
            "and pass its folder as root."
        )
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        missing_columns = [name for name in REQUIRED_COLUMNS if name not in columns]
        if missing_columns:
            raise ValueError(
                f"MedLingo CSV {path} is missing columns {missing_columns}; "
                f"found {columns}"
            )
        first_line_of_item: dict[tuple[str, str], int] = {}
        for line_number, row in enumerate(reader, start=2):
            empty_fields = [
                name for name in REQUIRED_COLUMNS if not (row[name] or "").strip()
            ]
            if empty_fields:
                raise ValueError(
                    f"MedLingo CSV {path} line {line_number} has empty fields "
                    f"{empty_fields}"
                )
            if not row["question"].strip().startswith(DEMONSTRATION_WITH_CONTEXT):
                raise ValueError(
                    f"MedLingo CSV {path} line {line_number} question does not "
                    f"start with the demonstration {DEMONSTRATION_WITH_CONTEXT!r}"
                )
            item = (row["word1"].strip(), row["question"].strip())
            if item in first_line_of_item:
                raise ValueError(
                    f"MedLingo CSV {path} line {line_number} duplicates line "
                    f"{first_line_of_item[item]} (term {item[0]!r})"
                )
            first_line_of_item[item] = line_number
    if not first_line_of_item:
        raise ValueError(f"MedLingo CSV {path} has no rows")
    return len(first_line_of_item)


class MedLingoDataset(BaseDataset):
    """MedLingo: clinical jargon from MIMIC-IV notes in minimal context.

    MedLingo was built by `Jia, Sontag and Agrawal (2025)
    <https://arxiv.org/abs/2505.15024>`_ to test whether language models
    understand the abbreviations and shorthand used in real clinical notes.
    It holds 100 terms mined from MIMIC-IV discharge notes. Each term comes
    with a one-shot cloze question that gives only a minimal clinical
    sentence, so the context does not reveal the answer.

    Each CSV row becomes one record with event type ``questions`` and the
    attributes ``word1`` (the term), ``word2`` (its expansion), ``question``
    (the one-shot prompt) and ``answer`` (the reference answer the paper
    scored against). The file has no patient identifier, so
    :class:`BaseDataset` uses each row's 0-based position as ``patient_id``.

    Getting the data:
        - Source: https://github.com/Flora-jia-jfr/diagnosing_our_datasets
        - Access: public download, no MIMIC credentialing needed.
        - File: ``datasets/MedLingo/questions.csv``.
        - ``root``: the folder holding ``questions.csv``.

    The source repository has no license, so PyHealth neither bundles nor
    downloads the file.

    Args:
        root: Folder holding ``questions.csv``.
        dataset_name: Name of the dataset. Defaults to ``"medlingo"``.
        config_path: Optional YAML config. Defaults to the bundled
            ``medlingo.yaml``.
        cache_dir: Optional cache directory forwarded to
            :class:`BaseDataset`.
        num_workers: Number of worker processes for task processing.
        dev: Whether to load a small subset for development.

    Raises:
        FileNotFoundError: ``questions.csv`` is missing.
        ValueError: The CSV is missing columns, has empty fields, has a
            question without the paper's demonstration, or has duplicate
            items.

    Examples:
        >>> from pyhealth.datasets import MedLingoDataset
        >>> dataset = MedLingoDataset(root="/data/medlingo")  # doctest: +SKIP
        >>> samples = dataset.set_task()  # doctest: +SKIP
        >>> samples[0]["term"]  # doctest: +SKIP
        'PRN'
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
            logger.info("No config path provided, using default config")
            config_path = str(Path(__file__).parent / "configs" / "medlingo.yaml")
        table_config = load_yaml_config(config_path).tables.get("questions")
        if table_config is None:
            raise ValueError(
                f"MedLingo config {config_path} must define a 'questions' table"
            )
        item_count = validate_medlingo_csv(Path(root) / table_config.file_path)
        logger.info(f"MedLingo CSV has {item_count} items")
        super().__init__(
            root=root,
            tables=["questions"],
            dataset_name=dataset_name or "medlingo",
            config_path=config_path,
            cache_dir=cache_dir,
            num_workers=num_workers,
            dev=dev,
        )

    @property
    def default_task(self) -> ClinicalJargonExpansion:
        """Returns the default task: one-shot expansion with context.

        Returns:
            A :class:`~pyhealth.tasks.ClinicalJargonExpansion` set up as in
            the paper.

        Examples:
            >>> from pyhealth.datasets import MedLingoDataset
            >>> MedLingoDataset("/data/medlingo").default_task.shots
            ... # doctest: +SKIP
            1
        """
        return ClinicalJargonExpansion()
