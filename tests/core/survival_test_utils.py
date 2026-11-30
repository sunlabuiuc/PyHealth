# Authors: Aritra Saha and Ugochukwu Njoku.
# Survival Mixture Density Networks, Han et al., MLHC 2022.
# https://proceedings.mlr.press/v182/han22a.html
"""Small infrastructure helpers for the survival integration tests."""

from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def threaded_csv_loading() -> Iterator[None]:
    """No-op context manager retained for survival test compatibility.

    Event table building now runs in-process with Polars rather than spawning
    child Dask worker processes.
    """
    yield
