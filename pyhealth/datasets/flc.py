# Authors: Brian Paspuel (bpaspuel3) and Oladele Oluwaseun (ooladele8).
# Distributionally Robust Survival Analysis: A Novel Fairness Loss Without
# Demographics, Hu and Chen, ML4H 2022. https://arxiv.org/abs/2211.10508
"""Serum free light chain (FLC) survival dataset."""

import csv
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .base_dataset import BaseDataset

if TYPE_CHECKING:
    from pyhealth.tasks import SurvivalFairnessFLC

FLC_COLUMNS = (
    "age",
    "sex",
    "sample.yr",
    "kappa",
    "lambda",
    "flc.grp",
    "creatinine",
    "mgus",
    "futime",
    "death",
    "chapter",
)
_BINARY_LABELS = {
    "mgus": {"0": "0", "no": "0", "1": "1", "yes": "1"},
    "death": {"0": "0", "alive": "0", "1": "1", "dead": "1"},
}
_MISSING = ("", "NA", "?")


def _read_arff(path: Path) -> list[dict]:
    """Read the dense, single-relation ARFF layout used for flchain.

    Args:
        path: ARFF file to read.

    Returns:
        One ``{column: value}`` dictionary per data row.

    Example:
        >>> rows = _read_arff(Path("flchain.arff"))
        >>> rows[0]["age"]
        '60'
    """
    names, rows, in_data = [], [], False
    with path.open(newline="") as stream:
        for line in stream:
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            if in_data:
                values = next(csv.reader([line], quotechar="'"))
                if len(values) != len(names):
                    raise ValueError(f"{path.name}: malformed data row {len(rows)}")
                rows.append(dict(zip(names, values)))
            elif line.lower().startswith("@attribute"):
                names.append(line.split()[1].strip("'\""))
            elif line.lower().startswith("@data"):
                in_data = True
    return rows


def prepare_flc_csv(source: str | Path, output_dir: str | Path) -> Path:
    """Convert a local copy of ``flchain`` into the ``flc.csv`` this loader reads.

    Accepts either a CSV export of R's ``survival::flchain``
    (``write.csv(flchain, "flchain.csv")``) or the ``flchain.arff`` file that
    ships with scikit-survival (``sksurv/datasets/data/flchain.arff``).
    ``mgus`` and ``death`` are written as 0/1, missing values as blanks, and
    each row receives the identifier ``flc_<row>`` in source order. No row is
    dropped and no value is imputed. Splits are made on these identifiers, so
    team members must start from the same source file.

    Args:
        source: Path to the ``.csv`` or ``.arff`` source file.
        output_dir: Directory in which to write ``flc.csv``.

    Returns:
        Path of the written file.

    Raises:
        ValueError: If columns are missing, the file has no rows, or ``mgus``
            or ``death`` holds an unknown value.

    Examples:
        >>> from pyhealth.datasets import prepare_flc_csv
        >>> prepare_flc_csv("flchain.arff", "/data/flc")  # doctest: +SKIP
    """
    source = Path(source).expanduser()
    if source.suffix.lower() == ".arff":
        rows = _read_arff(source)
    else:
        with source.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("FLC source file has no data rows")
    missing = set(FLC_COLUMNS) - set(rows[0])
    if missing:
        raise ValueError(f"FLC source missing columns: {sorted(missing)}")

    cleaned = []
    for index, row in enumerate(rows):
        out = {"source_id": f"flc_{index}"}
        for column in FLC_COLUMNS:
            value = (row[column] or "").strip()
            value = "" if value in _MISSING else value
            if column in _BINARY_LABELS:
                try:
                    value = _BINARY_LABELS[column][value.lower()]
                except KeyError as exc:
                    raise ValueError(
                        f"FLC row {index}: unknown {column} {value!r}"
                    ) from exc
            out[column] = value
        cleaned.append(out)

    output = Path(output_dir).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    path = output / "flc.csv"
    if path.resolve() == source.resolve():
        raise ValueError("output_dir would overwrite the source file")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["source_id", *FLC_COLUMNS])
        writer.writeheader()
        writer.writerows(cleaned)
    return path


class FLCDataset(BaseDataset):
    """Serum free light chain study of mortality (Dispenzieri et al., 2012).

    7,874 residents of Olmsted County, Minnesota, aged 50 or older, with
    follow-up in days (``futime``) and a death indicator (``death``). The data
    is public as ``flchain`` in the R ``survival`` package; build ``flc.csv``
    with :func:`~pyhealth.datasets.prepare_flc_csv`. No network request is
    made. ``chapter`` (cause of death) is only recorded for patients who died,
    so it must never be used as a predictor.

    Args:
        root: Directory containing ``flc.csv``.
        tables: Optional table selection; only ``["flc"]`` is supported.
        dataset_name: Optional name, default ``"flc"``.
        config_path: Optional YAML configuration with the same columns.
        **kwargs: Other :class:`~pyhealth.datasets.BaseDataset` options.

    Raises:
        ValueError: For unsupported tables, missing columns, an empty file or
            duplicate or blank identifiers.

    Examples:
        >>> from pyhealth.datasets import FLCDataset
        >>> dataset = FLCDataset(root="/data/flc")  # doctest: +SKIP
        >>> samples = dataset.set_task()  # doctest: +SKIP
    """

    def __init__(
        self,
        root: str,
        tables: list[str] | None = None,
        dataset_name: str | None = None,
        config_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Check ``flc.csv`` and build the dataset. See the class docstring.

        Args:
            root: Folder holding the prepared ``flc.csv``.
            tables: Must be None or ``["flc"]``.
            dataset_name: Optional name; defaults to ``"flc"``.
            config_path: Optional YAML config; defaults to the packaged ``flc.yaml``.
            **kwargs: Passed to ``BaseDataset``, such as ``cache_dir`` and
                ``num_workers``.

        Example:
            >>> dataset = FLCDataset(root="data/flc")
        """
        tables = ["flc"] if tables is None else tables
        if tables != ["flc"]:
            raise ValueError('FLCDataset supports only tables=["flc"]')
        root_path = Path(root).expanduser().resolve()
        path = root_path / "flc.csv"
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            missing = {"source_id", *FLC_COLUMNS} - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"FLC CSV missing columns: {sorted(missing)}")
            ids = [row["source_id"] for row in reader]
        if not ids:
            raise ValueError("FLC CSV must contain at least one row")
        if any(not i or not i.strip() for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("FLC source_id values must be nonempty and unique")
        super().__init__(
            root=str(root_path),
            tables=tables,
            dataset_name=dataset_name or "flc",
            config_path=config_path or str(Path(__file__).parent / "configs/flc.yaml"),
            **kwargs,
        )

    @property
    def default_task(self) -> "SurvivalFairnessFLC":
        """Six-feature survival task with unscaled features.

        Returns:
            An unscaled ``SurvivalFairnessFLC`` task.

        Example:
            >>> dataset = FLCDataset(root="data/flc")
            >>> samples = dataset.set_task(dataset.default_task)
        """
        from pyhealth.tasks import SurvivalFairnessFLC

        return SurvivalFairnessFLC()
