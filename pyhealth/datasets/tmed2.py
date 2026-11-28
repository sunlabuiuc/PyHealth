"""TMED-2 study metadata with the original SAMIL patient partitions.

CS 598 Team 12 reproduction of Huang, Wessler and Hughes (MLHC 2023).
Paper: https://proceedings.mlr.press/v219/huang23a.html
"""

import csv
import hashlib
import io
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from filelock import FileLock

from pyhealth.tasks.tmed2_as import TMED2AorticStenosis

from .base_dataset import BaseDataset, _event_parquet_options
from .splitter import Split

_PARTITIONS = ("train", "val", "test")
_DIAGNOSIS = {
    "no_AS": 0,
    "mild_AS": 1,
    "mildtomod_AS": 1,
    "moderate_AS": 2,
    "severe_AS": 2,
}


def _patient_id(study: str) -> str:
    match = re.fullmatch(r"(\d+)s\d+", study)
    if match is None:
        raise ValueError(f"Invalid TMED-2 study ID: {study!r}")
    return match[1]


class TMED2Split(Split):
    """Apply one author-supplied split with all studies of a patient together.

    Args:
        parts: Mapping from train, val and test to the release's study IDs.

    Examples:
        >>> split = TMED2Split({"train": ["1s1"], "val": ["2s1"], "test": ["3s1"]})
        >>> [part.tolist() for part in split.split_indices({"1": [0], "3": [1]})]
        [[0], [], [1]]
    """

    def __init__(self, parts: Mapping[str, Sequence[str]]) -> None:
        self.patient_part = {}
        studies = set()
        for index, name in enumerate(_PARTITIONS):
            if not parts[name]:
                raise ValueError(f"TMED-2 {name} partition is empty.")
            for study in parts[name]:
                if study in studies:
                    raise ValueError(f"Duplicate TMED-2 split entry: {study}")
                studies.add(study)
                patient = _patient_id(study)
                if self.patient_part.setdefault(patient, index) != index:
                    raise ValueError(f"TMED-2 patient {patient} crosses partitions.")

    def split_indices(
        self, patient_to_index: Mapping[str, Sequence[int]]
    ) -> list[np.ndarray]:
        """Return train, validation and test sample indices in that order.

        Args:
            patient_to_index: Map of patient IDs to the indices of their samples.

        Returns:
            One sorted integer array per partition.
        """
        parts = [[], [], []]
        for patient, indices in patient_to_index.items():
            parts[self.patient_part[patient]].extend(indices)
        return [np.asarray(sorted(indices), dtype=np.int64) for indices in parts]

    def to_dict(self) -> dict[str, str | dict[str, int]]:
        """Return the patient partition assignment for PyHealth's cache key."""
        return {"kind": "tmed2", "patient_part": self.patient_part}


class TMED2Dataset(BaseDataset):
    """Group deidentified TMED-2 PNG frames by study and patient.

    Args:
        root: Licensed TMED-2 release root or the
            ``view_and_diagnosis_labeled_set`` directory itself. Both the labeled
            and unlabeled image folders of this subset are used.
        metadata_dir: The authors' SAMIL ``data_info`` directory, containing
            ``TMED2SummaryTable.csv`` and ``DataPartition``.
        cache_dir: Writable destination for image metadata and PyHealth caches.
        split_seed: Author partition seed, one of 0, 1 or 2.
        relevance_csv: Optional study/image scores from a frozen view classifier.
            Columns: ``study,image,relevance``, where relevance is P(PLAX)+P(PSAX).
            Supply scores for every training image when training with supervision.
        num_workers: Number of PyHealth processing workers.

    Examples:
        With an extracted release and the authors' metadata::

            >>> dataset = TMED2Dataset(  # doctest: +SKIP
            ...     root="/data/TMED2", metadata_dir="/code/SAMIL/data_info",
            ...     cache_dir="/cache/tmed2",
            ... )
            >>> train, val, test = dataset.set_task(  # doctest: +SKIP
            ...     split=dataset.official_split,
            ... )
    """

    def __init__(
        self,
        root: str | Path,
        metadata_dir: str | Path,
        cache_dir: str | Path,
        split_seed: int = 0,
        relevance_csv: str | Path | None = None,
        num_workers: int = 1,
    ) -> None:
        if split_seed not in (0, 1, 2):
            raise ValueError("TMED-2 split_seed must be 0, 1, or 2.")
        root = Path(root).resolve()
        metadata_dir = Path(metadata_dir)
        partition_dir = (
            metadata_dir
            / "DataPartition"
            / f"seed{split_seed}"
            / "DEV479"
            / "FullyLabeledSet_studies"
        )
        parts = {}
        for name in _PARTITIONS:
            with (partition_dir / f"{name}_studies.csv").open(
                encoding="utf-8-sig", newline=""
            ) as stream:
                parts[name] = [row["study"] for row in csv.DictReader(stream)]
        self.official_split = TMED2Split(parts)
        studies = set().union(*parts.values())

        labels = {}
        with (metadata_dir / "TMED2SummaryTable.csv").open(
            encoding="utf-8-sig", newline=""
        ) as stream:
            for row in csv.DictReader(stream):
                study = row["patient_study"]
                if study in studies:
                    label = _DIAGNOSIS.get(row["diagnosis_label"])
                    if label is None or labels.setdefault(study, label) != label:
                        raise ValueError(
                            f"Invalid or conflicting diagnosis for {study}."
                        )
        if missing := studies - labels.keys():
            raise ValueError(f"Missing TMED-2 diagnosis for {min(missing)}.")

        scores = {}
        if relevance_csv is not None:
            with Path(relevance_csv).open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    key = (row["study"], row["image"])
                    score = float(row["relevance"])
                    if not 0 <= score <= 1 or key in scores:
                        raise ValueError(f"Invalid or duplicate view score for {key}.")
                    scores[key] = score

        subset = root / "view_and_diagnosis_labeled_set"
        if not subset.is_dir():
            subset = root
        structured = subset / "structured"
        image_root = structured if structured.is_dir() else subset
        manifest = io.StringIO(newline="")
        writer = csv.writer(manifest)
        writer.writerow(("subject", "study", "image_path", "diagnosis", "relevance"))
        images_by_study = {study: set() for study in studies}
        for folder in (image_root, image_root / "labeled", image_root / "unlabeled"):
            for image in folder.glob("*.png"):
                study = image.name.split("_", 1)[0]
                if study in studies:
                    images_by_study[study].add(image)
            for study in studies:
                images_by_study[study].update((folder / study).glob("*.png"))
        matched_scores = set()
        for study in sorted(studies):
            images = sorted(images_by_study[study])
            if not images:
                raise FileNotFoundError(f"No PNG frames for {study} in {image_root}.")
            names = set()
            for image in images:
                if image.name in names:
                    raise ValueError(
                        f"Duplicate TMED-2 frame name in {study}: {image.name}"
                    )
                names.add(image.name)
                key = (study, image.name)
                score = scores.get(key, -1)
                if score != -1:
                    matched_scores.add(key)
                writer.writerow(
                    (_patient_id(study), study, str(image), labels[study], score)
                )
        if unknown_scores := scores.keys() - matched_scores:
            raise ValueError(
                f"View score lacks a matching frame: {min(unknown_scores)}."
            )

        data = manifest.getvalue().encode("utf-8")
        prepared = (
            Path(cache_dir).resolve()
            / "tmed2-manifests"
            / hashlib.sha256(data).hexdigest()
        )
        prepared.mkdir(parents=True, exist_ok=True)
        index = prepared / "images.csv"
        with FileLock(str(index) + ".lock"):
            if not index.exists():
                temporary = index.with_suffix(".tmp")
                temporary.write_bytes(data)
                temporary.replace(index)
        super().__init__(
            root=str(prepared),
            tables=["tmed2_images"],
            dataset_name="tmed2",
            config_path=str(Path(__file__).parent / "configs" / "tmed2.yaml"),
            cache_dir=cache_dir,
            num_workers=num_workers,
        )

    def _event_transform(self, output_dir: Path) -> None:
        """Materialize the small frame index without starting a Dask cluster."""
        try:
            events = self.load_data()
            events.sort_values("patient_id").to_parquet(
                output_dir,
                write_index=False,
                compute_kwargs={"scheduler": "synchronous"},
                **_event_parquet_options(events.dtypes),
            )
        finally:
            self.clean_tmpdir()

    @property
    def default_task(self) -> TMED2AorticStenosis:
        """Return the study-level aortic stenosis severity task."""
        return TMED2AorticStenosis()
