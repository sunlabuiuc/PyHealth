from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


@pytest.fixture(scope="module")
def hirid_tmp_root():
    """Keep shared synthetic HiRID tables and caches for one test module."""
    with TemporaryDirectory(dir="/tmp", prefix="pyhealth-hirid-") as directory:
        yield Path(directory)


@pytest.fixture
def labtop_tmp_path():
    """Remove each test's generated files even if its assertions fail."""
    with TemporaryDirectory(dir="/tmp", prefix="pyhealth-labtop-") as directory:
        yield Path(directory)
