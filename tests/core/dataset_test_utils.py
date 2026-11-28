# Authors: Aritra Saha and Ugochukwu Njoku.
# Survival Mixture Density Networks, Han et al., MLHC 2022.
# https://proceedings.mlr.press/v182/han22a.html
"""Shared infrastructure for dataset integration tests."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

from distributed import LocalCluster


@contextmanager
def threaded_event_loading() -> Iterator[None]:
    """Build the real event cache without starting Dask worker processes."""

    def cluster(**kwargs: Any) -> LocalCluster:
        return LocalCluster(**{**kwargs, "processes": False})

    with patch("pyhealth.datasets.base_dataset.DaskCluster", cluster):
        yield
