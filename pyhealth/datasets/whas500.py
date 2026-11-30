# Contributors: Ojan Salemi (osalemi3), Zixuan Chai (zchai36)
# Paper: Distributionally Robust Learning in Survival Analysis (CHIL 2025)
# Paper URL: https://arxiv.org/abs/2506.01348

"""PyHealth adapter for the Worcester Heart Attack Study (WHAS500)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from ._whas500_data import (
    CSV_FILENAME,
    prepare_whas500_csv,
    validate_whas500_csv,
)
from .base_dataset import BaseDataset

if TYPE_CHECKING:
    from ..tasks.whas500_survival import WHAS500SurvivalPrediction


class WHAS500Dataset(BaseDataset):
    """One-row-per-patient survival data from the Worcester Heart Attack Study.

    The public WHAS500 benchmark contains 500 records, 14 predictors, observed
    duration in days, and a right-censoring indicator. A canonical CSV is
    produced by :func:`prepare_whas500_csv` from scikit-survival's bundled data.
    Raw study records are not included in PyHealth or its unit tests.

    Args:
        root: Directory containing the canonical whas500.csv file.
        tables: Optional table selection; the only supported table is whas500.
        dataset_name: Name to use for PyHealth caching.
        config_path: Optional YAML compatible with the canonical CSV schema.
        **kwargs: Arguments of BaseDataset, including cache_dir and num_workers.

    Examples:
        >>> from pyhealth.datasets.whas500 import WHAS500Dataset
        >>> from pyhealth.datasets.whas500 import prepare_whas500_csv
        >>> prepare_whas500_csv("data/whas500")  # doctest: +SKIP
        >>> data = WHAS500Dataset("data/whas500")  # doctest: +SKIP
        >>> samples = data.set_task()  # doctest: +SKIP

    Note:
        The timestamp is an artificial index for PyHealth's event format.
        These historical benchmark predictors include length of stay; this
        dataset is not a prospective prediction-at-admission clinical tool.
    """

    def __init__(
        self,
        root: str | Path,
        tables: Sequence[str] | None = None,
        dataset_name: str | None = None,
        config_path: str | Path | None = None,
        **kwargs: Any,
    ) -> None:
        selected = ["whas500"] if tables is None else list(tables)
        if selected != ["whas500"]:
            raise ValueError("WHAS500Dataset supports only tables=['whas500']")
        root_path = Path(root).expanduser().resolve()
        validate_whas500_csv(root_path / CSV_FILENAME)
        config = (
            Path(config_path)
            if config_path is not None
            else Path(__file__).parent / "configs" / "whas500.yaml"
        )
        super().__init__(
            root=str(root_path),
            tables=selected,
            dataset_name=dataset_name or "whas500",
            config_path=str(config),
            **kwargs,
        )

    @property
    def default_task(self) -> WHAS500SurvivalPrediction:
        """Return a fresh right-censored survival task for this dataset."""
        from ..tasks.whas500_survival import WHAS500SurvivalPrediction

        return WHAS500SurvivalPrediction()


# Public convenience function for one-time preparation from scikit-survival.
__all__ = ["WHAS500Dataset", "prepare_whas500_csv"]
