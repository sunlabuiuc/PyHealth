"""Retinopathy of prematurity (ROP) fundus image datasets.

Contributor: Patthamon Charaschimpleekul (GitHub: PatthamonCharaschimpleekul)

Two public datasets of retinal (fundus) images of premature infants, loaded
into one shared metadata layout so that a task written for one also runs on
the other, which is what a train-on-one, test-on-the-other transfer study
needs:

- :class:`FARFUMROPDataset`: FARFUM-RoP (Farabi Eye Hospital, Tehran; one
  RetCam camera), 1,533 images of 68 infants, each graded Normal / Pre-Plus /
  Plus by a five-member panel.
- :class:`TimkovicROPDataset`: the Ostrava infant retinal dataset (three
  cameras), 6,004 images of 188 infants in 484 dated exams, with ROP stage
  and plus form per exam.

Shared columns of the metadata CSV (one row per image): ``patient_id``,
``image_id``, ``path``, ``source`` (``"farfum"`` or ``"timkovic"``),
``device``, ``sex`` (``"F"``/``"M"``), ``gestational_age`` (weeks),
``birth_weight`` (grams), ``exam_id``, ``postmenstrual_age`` (weeks at the
exam, empty for FARFUM), ``plus_status`` (``"normal"``, ``"pre_plus"`` or
``"plus"``), ``rop_stage`` (ICROP stage 1-5, empty when unknown or no ROP)
and ``rop_status`` (``"none"``, ``"active"``, ``"treated"`` or
``"other"`` for non-ROP findings; empty when unknown). Each class adds its
own source columns on top.
"""

import hashlib
import logging
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd
from filelock import FileLock

from .base_dataset import BaseDataset
from .imaging.io import _resolve_metadata_dir

logger = logging.getLogger(__name__)

PLUS_STATUSES = ("normal", "pre_plus", "plus")
"""The three plus-disease grades, in order of severity."""

SHARED_COLUMNS = (
    "patient_id",
    "image_id",
    "path",
    "source",
    "device",
    "sex",
    "gestational_age",
    "birth_weight",
    "exam_id",
    "postmenstrual_age",
    "plus_status",
    "rop_stage",
    "rop_status",
)
"""Columns every ROP dataset writes, in this order, before its own."""

_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def majority_stage(votes: list[Any]) -> int | None:
    """Return the strict-majority ICROP stage of the experts' stage votes.

    Non-numeric votes (``"?"``, empty) are ignored. At least two numeric
    votes are needed, and the most common stage must beat the runner-up.

    Args:
        votes: The experts' stage cells as released.

    Returns:
        The stage, or None when there is no strict majority.

    Examples:
        >>> majority_stage(["2", "2", "3", "?", None])
        2
        >>> majority_stage(["2", "3"]) is None, majority_stage(["2"]) is None
        (True, True)
    """
    numbers = [int(v) for v in votes if str(v).strip().isdigit()]
    if len(numbers) < 2:
        return None
    counts = pd.Series(numbers).value_counts()
    if len(counts) > 1 and counts.iloc[0] == counts.iloc[1]:
        return None
    return int(counts.index[0])


def _read_table(path: Path) -> pd.DataFrame:
    """Read an ``.xlsx`` sheet (needs openpyxl) or a ``.csv`` export of it.

    Args:
        path: The ``.xlsx`` or ``.csv`` file. A ``.csv`` with the same stem
            is used when the ``.xlsx`` is missing.

    Returns:
        The first sheet, every cell as a string (empty cells as NaN).

    Raises:
        FileNotFoundError: If neither file exists.
        ImportError: If only the ``.xlsx`` exists and openpyxl is missing.

    Examples:
        >>> _read_table(Path("/missing/Dataset_Labels.xlsx"))
        Traceback (most recent call last):
            ...
        FileNotFoundError: Neither /missing/Dataset_Labels.xlsx nor ...
    """
    csv = path.with_suffix(".csv")
    if path.suffix.lower() == ".csv" or (not path.exists() and csv.exists()):
        return pd.read_csv(csv, dtype=str)
    if not path.exists():
        raise FileNotFoundError(f"Neither {path} nor {csv} exists.")
    try:
        import openpyxl  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            f"Reading {path.name} needs the optional package openpyxl "
            f"(`pip install openpyxl`), or save the sheet as {csv.name}."
        ) from exc
    return pd.read_excel(path, engine="openpyxl", dtype=str)


def _index_images(root: Path) -> dict[str, Path]:
    """Map image file stems under ``root`` (any depth) to their paths.

    When two files share a stem the first in sorted path order wins, and
    one warning counts the copies left out. The Kaggle copy of the Ostrava
    data holds each image three times (``images``, ``images_stack`` and
    ``images_stack_without_captions``); sorted order keeps ``images``.

    Args:
        root: Folder to search.

    Returns:
        ``{stem: path}`` for every ``.jpg``, ``.jpeg`` or ``.png`` file.

    Examples:
        >>> _index_images(Path("/missing"))
        {}
    """
    index: dict[str, Path] = {}
    if not root.is_dir():
        return index
    duplicates = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in _IMAGE_SUFFIXES or not path.is_file():
            continue
        if path.stem in index:
            duplicates.append(path)
            continue
        index[path.stem] = path
    if duplicates:
        logger.warning(
            "Left out %d images whose file name repeats an earlier one, e.g. %s",
            len(duplicates),
            duplicates[0],
        )
    return index


class _ROPImageDataset(BaseDataset):
    """Shared set-up of the ROP datasets: metadata cache, then BaseDataset."""

    default_table = "rop"
    _metadata_file = "rop-metadata-pyhealth.csv"
    _config_file = ""

    def __init__(
        self,
        root: str,
        dataset_name: str | None = None,
        config_path: str | None = None,
        cache_dir: str | None = None,
        metadata_dir: str | None = None,
        num_workers: int = 1,
        dev: bool = False,
        refresh_metadata: bool = False,
    ) -> None:
        self.source_root = Path(root).expanduser().resolve()
        if not self.source_root.is_dir():
            raise FileNotFoundError(f"Dataset root not found: {self.source_root}")
        name = dataset_name or self.default_dataset_name
        self.metadata_dir = (
            Path(metadata_dir).expanduser()
            if metadata_dir is not None
            else _resolve_metadata_dir(cache_dir, name)
        )
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_path = self.metadata_dir / self._metadata_file
        marker = self.metadata_dir / (self._metadata_file + ".key")
        key = self._source_key()
        with FileLock(str(self.metadata_path) + ".lock"):
            current = marker.read_text().strip() if marker.exists() else None
            if refresh_metadata or not self.metadata_path.exists() or current != key:
                self.prepare_metadata()
                marker.write_text(key)
        if config_path is None:
            config_path = str(Path(__file__).parent / "configs" / self._config_file)
        super().__init__(
            root=str(self.metadata_dir),
            tables=[self.default_table],
            dataset_name=name,
            config_path=config_path,
            cache_dir=cache_dir,
            num_workers=num_workers,
            dev=dev,
        )

    def _source_key(self) -> str:
        """A hash that changes when any file under the root changes."""
        digest = hashlib.sha256(str(self.source_root).encode())
        for folder, folders, files in os.walk(self.source_root):
            folders.sort()
            for name in sorted(files):
                path = Path(folder, name)
                stat = path.stat()
                entry = f"|{path}:{stat.st_size}:{stat.st_mtime_ns}"
                digest.update(entry.encode())
        return digest.hexdigest()

    def prepare_metadata(self) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def _write(self, frame: pd.DataFrame) -> None:
        """Write the metadata CSV with the shared columns first."""
        extra = [c for c in frame.columns if c not in SHARED_COLUMNS]
        frame = frame[list(SHARED_COLUMNS) + extra]
        frame.to_csv(self.metadata_path, index=False)
        logger.info(
            "Wrote %d %s images of %d infants to %s",
            len(frame),
            self.default_dataset_name,
            frame["patient_id"].nunique(),
            self.metadata_path,
        )

    @property
    def default_task(self) -> Any:
        """The default task: binary plus disease classification.

        Examples:
            >>> dataset = FARFUMROPDataset(root="/path/to/farfum")  # doctest: +SKIP
            >>> dataset.default_task.label_scheme  # doctest: +SKIP
            'binary'
        """
        from ..tasks.rop_classification import ROPPlusDiseaseClassification

        return ROPPlusDiseaseClassification()


_FARFUM_GRADES = {"1": "normal", "2": "pre_plus", "3": "plus"}
_FARFUM_EXPERTS = ("A", "B", "C", "D", "E")


_FARFUM_DETAILS = {
    "Patient.id": "patient_id",
    "Patient.BirthWeight": "birth_weight",
    "Patient.Gestation Age": "gestational_age",
    "Patient.Gender": "sex",
}


class FARFUMROPDataset(_ROPImageDataset):
    """FARFUM-RoP: plus-disease grades of infant fundus images.

    1,533 posterior-pole RetCam images (1600 x 1200 JPEG) of 68 premature
    infants from Farabi Eye Hospital, Tehran. Five pediatric
    ophthalmologists (A-E) graded every image independently as normal,
    pre-plus or plus (or left it ungraded), gave a stage when they could
    and recommended no treatment, revisit or treatment. The ``Label``
    column of ``Dataset_Labels.xlsx`` is the panel's final grade; it is
    ``plus_status`` here. One row per image; the PyHealth patient is the
    infant, so a :class:`~pyhealth.datasets.PatientSplit` keeps all images
    of an infant together. ``exam_id`` and ``postmenstrual_age`` are empty:
    the release has no exam dates.

    The panel gave one final plus grade but no final stage, so
    ``rop_stage`` is the strict majority of the experts' stage votes (at
    least two numeric votes; ``"?"`` ignored, see :func:`majority_stage`)
    and empty otherwise; ``stage_votes`` counts the numeric votes.
    ``rop_status`` is ``"active"`` where a majority stage exists and empty
    otherwise: the release does not mark ROP-free images. The released
    stage votes are 1-3.

    Own columns: ``grade_a`` ... ``grade_e`` (each expert's
    ``normal``/``pre_plus``/``plus``, empty when not graded), ``stage_a``
    ... ``stage_e`` (as released; ``"?"`` means unsure), ``decision_a`` ...
    ``decision_e`` (``no_treatment``, ``revisit`` or ``treatment``),
    ``n_graders`` (how many experts graded the image) and ``stage_votes``.

    Getting the data:
        - Source: Figshare collection
          https://doi.org/10.6084/m9.figshare.c.6721269.v2 (Akbari et al.,
          Scientific Data 11, 1176, 2024).
        - Download ``Dataset_Labels.xlsx``, ``Dataset_Details.xlsx`` (birth
          weight, gestational age, sex) and the 68 ``patientNN.rar``
          archives (about 2.2 GB). Figshare serves them to browsers only.
        - Unpack every archive into ``root`` (``tar -xf patient01.rar`` with
          the bsdtar that ships with Windows 10/11 and macOS, or
          ``unrar x``). Images are found at any depth by file name, so
          ``root/patient01/patient01/<image>.jpg`` and
          ``root/<image>.jpg`` both work. A CSV export of either sheet
          (same name, ``.csv``) can replace the ``.xlsx``, which otherwise
          needs openpyxl.

    Licence:
        The data descriptor is CC BY-NC-ND 4.0, and the dataset is released
        for research and education. Check the Figshare page before other
        uses.

    Citation:
        Akbari, M., Pourreza, H.-R., Khalili Pour, E., et al. FARFUM-RoP, a
        dataset for computer-aided detection of retinopathy of prematurity.
        Scientific Data 11, 1176 (2024).
        https://doi.org/10.1038/s41597-024-03897-7

    Args:
        root: Folder with ``Dataset_Labels.xlsx`` and the unpacked images.
        dataset_name: Name of the dataset. Defaults to ``"farfum_rop"``.
        config_path: Table configuration YAML. Defaults to the bundled one.
        cache_dir: Directory for processed caches.
        metadata_dir: Directory for the metadata CSV. Defaults to
            ``<cache_dir or the PyHealth cache>/metadata/<dataset_name>``.
        num_workers: Number of workers for dataset processing.
        dev: Whether to limit the dataset to 1000 patients.
        refresh_metadata: Rebuild the metadata CSV even if it is current.

    Examples:
        >>> from pyhealth.datasets import FARFUMROPDataset
        >>> dataset = FARFUMROPDataset(root="/path/to/farfum")  # doctest: +SKIP
        >>> samples = dataset.set_task()  # doctest: +SKIP
    """

    default_dataset_name = "farfum_rop"
    _metadata_file = "farfum-rop-metadata-pyhealth.csv"
    _config_file = "farfum_rop.yaml"

    def prepare_metadata(self) -> None:
        """Write the metadata CSV, one row per labelled image found on disk.

        Label rows whose image is missing are dropped with a warning, so a
        partial download still loads.

        Raises:
            FileNotFoundError: If the labels sheet or every image is missing.
            ValueError: If the labels sheet lacks the image or label column.

        Examples:
            >>> dataset = FARFUMROPDataset(root="/path/to/farfum")  # doctest: +SKIP
            >>> dataset.prepare_metadata()  # doctest: +SKIP
        """
        raw = _read_table(self.source_root / "Dataset_Labels.xlsx")
        labels = self._parse_labels(raw)
        details = self._read_details()
        if details is not None:
            labels = labels.merge(details, on="patient_id", how="left")
        else:
            labels = labels.assign(sex=None, gestational_age=None, birth_weight=None)
        images = _index_images(self.source_root)
        labels["path"] = [
            str(images[i]) if i in images else None for i in labels["image_id"]
        ]
        missing = labels["path"].isna()
        if missing.all():
            raise FileNotFoundError(
                f"None of the {len(labels)} labelled images is under "
                f"{self.source_root}. Unpack the patientNN.rar archives there."
            )
        if missing.any():
            logger.warning(
                "Dropping %d of %d labelled FARFUM-RoP images missing from %s",
                int(missing.sum()),
                len(labels),
                self.source_root,
            )
        labels = labels[~missing].assign(
            source="farfum",
            device="RetCam",
            exam_id=None,
            postmenstrual_age=None,
        )
        self._write(labels)

    @staticmethod
    def _parse_labels(raw: pd.DataFrame) -> pd.DataFrame:
        """Turn the released labels sheet into one tidy row per image.

        The sheet has a two-row header: the first row names the experts
        (A-E) and ``Label``; the second names each expert's three columns.
        Columns are read by position: patient, image name, then grade,
        stage and decision for each of A-E, then the panel label.

        Args:
            raw: The sheet as read by pandas (first row as header).

        Returns:
            ``patient_id``, ``image_id``, ``plus_status``, ``grade_*``,
            ``stage_*``, ``decision_*`` and ``n_graders``.

        Examples:
            >>> header = ["", "", "A", "", "", "B", "", "", "C", "", "",
            ...           "D", "", "", "E", "", "", "Label"]
            >>> row = ["patient01", "img.1", "3", "2", "teatment"] + ["0", "", ""] * 4
            >>> raw = pd.DataFrame([row + ["3"]], columns=header)
            >>> tidy = FARFUMROPDataset._parse_labels(raw)
            >>> columns = ["patient_id", "plus_status", "grade_a", "decision_a"]
            >>> tidy[columns + ["n_graders"]].values.tolist()
            [['patient01', 'plus', 'plus', 'treatment', 1]]
        """
        if raw.shape[1] < 18:
            raise ValueError(
                f"Expected 18 columns in Dataset_Labels, got {raw.shape[1]}."
            )
        body = raw.iloc[:, :18].copy()
        body.columns = range(18)
        body = body[body[1].notna() & body[17].notna()]
        body = body[body[17].astype(str).str.strip().isin(_FARFUM_GRADES)]
        if body.empty:
            raise ValueError("No labelled rows in Dataset_Labels.")
        out = pd.DataFrame(
            {
                "patient_id": body[0].ffill().astype(str).str.strip(),
                "image_id": body[1].astype(str).str.strip(),
                "plus_status": body[17].astype(str).str.strip().map(_FARFUM_GRADES),
            }
        )
        graders = 0
        for k, expert in enumerate(_FARFUM_EXPERTS):
            grade = body[2 + 3 * k].astype(str).str.strip().map(_FARFUM_GRADES)
            stage = body[3 + 3 * k].where(body[3 + 3 * k].notna(), None)
            decision = (
                body[4 + 3 * k]
                .astype(str)
                .str.strip()
                .replace({"teatment": "treatment", "nan": None})
            )
            out[f"grade_{expert.lower()}"] = grade
            out[f"stage_{expert.lower()}"] = stage
            out[f"decision_{expert.lower()}"] = decision
            graders = graders + grade.notna().astype(int)
        out["n_graders"] = graders
        votes = out[[f"stage_{e.lower()}" for e in _FARFUM_EXPERTS]].values.tolist()
        stages = [majority_stage(v) for v in votes]
        out["rop_stage"] = stages
        out["stage_votes"] = [sum(str(x).strip().isdigit() for x in v) for v in votes]
        out["rop_status"] = ["active" if s is not None else None for s in stages]
        return out.reset_index(drop=True)

    def _read_details(self) -> pd.DataFrame | None:
        """Read birth weight, gestational age and sex per infant.

        Returns:
            One row per infant, or None without a Dataset_Details file.

        Raises:
            ValueError: If the sheet lacks one of the released columns.
        """
        try:
            raw = _read_table(self.source_root / "Dataset_Details.xlsx")
        except FileNotFoundError:
            logger.info("No Dataset_Details; sex, weight and age stay empty.")
            return None
        raw.columns = [str(c).strip() for c in raw.columns]
        missing = [c for c in _FARFUM_DETAILS if c not in raw.columns]
        if missing:
            raise ValueError(
                f"Dataset_Details lacks the columns {missing}; "
                f"found {list(raw.columns)}."
            )
        raw = raw[list(_FARFUM_DETAILS)].rename(columns=_FARFUM_DETAILS)
        raw["patient_id"] = raw["patient_id"].astype(str).str.strip()
        raw["sex"] = (
            raw["sex"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({"boy": "M", "girl": "F", "male": "M", "female": "F"})
        )
        for column in ("birth_weight", "gestational_age"):
            raw[column] = pd.to_numeric(raw[column], errors="coerce")
        return raw


_TIMKOVIC_NAME = re.compile(
    r"^(?P<patient>\d+)_(?P<sex>[FM])_GA(?P<ga>\d+)_BW(?P<bw>\d+)"
    r"_PA(?P<pa>\d+(?:\.\d+)?)"
    r"_DG(?P<dg>\d+)_PF(?P<pf>\d)_(?P<device>[A-Za-z]*\d+)_S(?P<series>\d+)"
    r"_(?P<number>\d+)$"
)
"""Image file stem, e.g. ``001_F_GA41_BW2905_PA44_DG2_PF0_D1_S01_1``."""

TIMKOVIC_DIAGNOSES = {
    0: "physiological",
    1: "ROP 0",
    2: "ROP 1",
    3: "ROP 2",
    4: "ROP 3",
    5: "ROP 4A",
    6: "ROP 4B",
    7: "ROP 5",
    8: "AP-ROP",
    9: "st.p. ROP",
    10: "hamartoms",
    11: "hemorrhage",
    12: "hypoplasia n.II",
    13: "toxoplasma",
}
"""Diagnosis codes of the Ostrava dataset (``infant_retinal_database_info.xlsx``)."""

_TIMKOVIC_STAGES = {2: 1, 3: 2, 4: 3, 5: 4, 6: 4, 7: 5}
_TIMKOVIC_STATUS = {0: "none", 1: "none", 8: "active", 9: "treated"}
_TIMKOVIC_PLUS = {0: "normal", 1: "pre_plus", 2: "plus"}
_TIMKOVIC_DEVICES = {
    "1": "Clarity RetCam 3",
    "2": "Phoenix ICON",
    "3": "Natus RetCam Envision",
}


_TIMKOVIC_INFO_FILE = "infant_retinal_database_info.csv"


def parse_timkovic_name(stem: str) -> dict[str, Any] | None:
    """Parse the metadata encoded in an Ostrava dataset image file name.

    Args:
        stem: File name without extension.

    Returns:
        The parsed fields, or None if the name does not follow the scheme.

    Examples:
        >>> info = parse_timkovic_name("043_F_GA24_BW650_PA32_DG8_PF2_D1_S01_3")
        >>> info["patient_id"], info["postmenstrual_age"], info["plus_status"]
        ('43', 32.0, 'plus')
        >>> info["diagnosis"], info["rop_stage"], info["device"]
        ('AP-ROP', None, 'Clarity RetCam 3')
        >>> parse_timkovic_name("readme") is None
        True
    """
    match = _TIMKOVIC_NAME.match(stem)
    if match is None:
        return None
    dg, pf = int(match["dg"]), int(match["pf"])
    device_code = re.sub(r"^\D+", "", match["device"])
    patient = str(int(match["patient"]))
    series = int(match["series"])
    return {
        "patient_id": patient,
        "image_id": stem,
        "sex": match["sex"],
        "gestational_age": int(match["ga"]),
        "birth_weight": int(match["bw"]),
        "postmenstrual_age": round(float(match["pa"]), 2),
        "exam_id": f"{patient}_S{series:02d}",
        "series": series,
        "image_number": int(match["number"]),
        "diagnosis_code": dg,
        "diagnosis": TIMKOVIC_DIAGNOSES.get(dg),
        "rop_stage": _TIMKOVIC_STAGES.get(dg),
        "rop_status": _TIMKOVIC_STATUS.get(
            dg, "active" if dg in _TIMKOVIC_STAGES else "other"
        ),
        "plus_form": pf,
        "plus_status": _TIMKOVIC_PLUS.get(pf),
        "device_code": match["device"],
        "device": _TIMKOVIC_DEVICES.get(device_code, match["device"]),
    }


class TimkovicROPDataset(_ROPImageDataset):
    """Ostrava infant retinal images with ROP stage and plus form per exam.

    6,004 RetCam / ICON fundus images of 188 infants, most of them preterm,
    from ROP screening at University Hospital Ostrava with three cameras
    (Clarity RetCam 3, Phoenix ICON, Natus RetCam Envision). Most infants
    were examined several times: an exam (``exam_id``, the released
    "series") is one visit, dated by ``postmenstrual_age`` in weeks, and all
    its images share its diagnosis and plus form. Two experts set both per
    exam (a third settled disagreements). The infant, exam and diagnosis
    fields come from the image file name, so any of the three released folder
    layouts works; exact ages come from the information file when present.

    The file names of 55 exams cut ``postmenstrual_age`` to whole weeks,
    while ``infant_retinal_database_info.csv`` keeps the days (33 against
    33.43). When that file is under ``root`` its ages are used; without it a
    warning is logged, because ages cut to weeks can move an exam into or
    out of a short prediction window.

    ``rop_stage`` is the ICROP stage for diagnosis codes ``ROP 1`` to
    ``ROP 5`` and empty otherwise. ``rop_status`` is ``"none"`` for
    physiological and ``ROP 0`` exams (``ROP 0`` is not an ICROP stage: an
    immature retina without ROP), ``"active"`` for stages 1-5 and
    aggressive posterior ROP, ``"treated"`` for status post ROP and
    ``"other"`` for the non-ROP findings (hamartoma, hemorrhage, optic nerve
    hypoplasia, toxoplasmosis). The release reports no pre-plus exams although
    its code list defines one, and only three infants have plus disease.

    Own columns: ``series``, ``image_number``, ``diagnosis_code``,
    ``diagnosis`` (name), ``plus_form`` (0/1/2 as released) and
    ``device_code``.

    Getting the data:
        - Source: Figshare (CC0), "Retinal Image Dataset of Infants and ROP
          Divided into Patients' Folders",
          https://doi.org/10.6084/m9.figshare.24565681.v1 (``images.zip``,
          2.7 GB), also on Kaggle as ``jananowakova/retinal-image-dataset-
          of-infants-and-rop``. Code-list descriptions:
          https://github.com/JanaNowakova/Retinal-Image-Dataset-of-Infants-and-ROP
        - Unzip into ``root``. Images are found at any depth; files whose
          names do not follow the scheme are skipped with a warning, and
          repeated file names (the Kaggle copy has every image in three
          folders) are counted once.
        - Put ``infant_retinal_database_info.csv`` there too. It is in the
          Kaggle download and in the GitHub repository, not in ``images.zip``.

    Licence:
        CC0 1.0 (public domain dedication), as stated in the data
        descriptor.

    Citation:
        Timkovič, J., Nowaková, J., Kubíček, J., et al. Retinal image dataset
        of infants and retinopathy of prematurity. Scientific Data 11, 814
        (2024). https://doi.org/10.1038/s41597-024-03409-7

    Args:
        root: Folder with the unzipped images.
        dataset_name: Name of the dataset. Defaults to ``"timkovic_rop"``.
        config_path: Table configuration YAML. Defaults to the bundled one.
        cache_dir: Directory for processed caches.
        metadata_dir: Directory for the metadata CSV. Defaults to
            ``<cache_dir or the PyHealth cache>/metadata/<dataset_name>``.
        num_workers: Number of workers for dataset processing.
        dev: Whether to limit the dataset to 1000 patients.
        refresh_metadata: Rebuild the metadata CSV even if it is current.

    Examples:
        >>> from pyhealth.datasets import TimkovicROPDataset
        >>> dataset = TimkovicROPDataset(root="/path/to/ostrava")  # doctest: +SKIP
        >>> samples = dataset.set_task()  # doctest: +SKIP
    """

    default_dataset_name = "timkovic_rop"
    _metadata_file = "timkovic-rop-metadata-pyhealth.csv"
    _config_file = "timkovic_rop.yaml"

    def prepare_metadata(self) -> None:
        """Write the metadata CSV, one row per correctly named image.

        Raises:
            FileNotFoundError: If no image under ``root`` follows the naming
                scheme.

        Examples:
            >>> dataset = TimkovicROPDataset(root="/path/to/ostrava")  # doctest: +SKIP
            >>> dataset.prepare_metadata()  # doctest: +SKIP
        """
        ages = self._read_ages()
        rows, skipped = [], []
        for stem, path in _index_images(self.source_root).items():
            info = parse_timkovic_name(stem)
            if info is None:
                skipped.append(stem)
                continue
            info["postmenstrual_age"] = ages.get(
                info["exam_id"], info["postmenstrual_age"]
            )
            rows.append({**info, "path": str(path), "source": "timkovic"})
        if skipped:
            logger.warning(
                "Skipped %d images whose names do not follow the scheme, e.g. %s",
                len(skipped),
                skipped[:3],
            )
        if not rows:
            raise FileNotFoundError(
                f"No Ostrava ROP images found under {self.source_root}. Unzip "
                "images.zip there."
            )
        self._write(pd.DataFrame(rows))

    def _read_ages(self) -> dict[str, float]:
        """Read the exact exam ages from the released information file.

        Returns:
            ``{exam_id: postmenstrual age in weeks}``, empty when the file is
            not under ``root``.

        Examples:
            >>> dataset = TimkovicROPDataset(root="/path/to/ostrava")  # doctest: +SKIP
            >>> dataset._read_ages()["143_S01"]  # doctest: +SKIP
            33.43
        """
        path = next(iter(sorted(self.source_root.rglob(_TIMKOVIC_INFO_FILE))), None)
        if path is None:
            logger.warning(
                "%s not found under %s; exam ages come from the file names, "
                "which cut some of them to whole weeks",
                _TIMKOVIC_INFO_FILE,
                self.source_root,
            )
            return {}
        frame = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
        columns = ["ID", "SERIE NUMBER (S)", "POSTCONCEPTUAL AGE (PA)"]
        return {
            f"{int(patient)}_S{int(series):02d}": round(float(age), 2)
            for patient, series, age in frame[columns].itertuples(index=False)
        }


__all__ = (
    "PLUS_STATUSES",
    "TIMKOVIC_DIAGNOSES",
    "FARFUMROPDataset",
    "TimkovicROPDataset",
    "majority_stage",
    "parse_timkovic_name",
)
