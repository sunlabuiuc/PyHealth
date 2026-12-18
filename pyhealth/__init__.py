import logging
import os
from pathlib import Path
import sys

__version__ = "2.1.0"

# package-level cache path (created lazily on first write)
BASE_CACHE_PATH = os.environ.get("PYHEALTH_CACHE_DIR") or os.path.join(
    str(Path.home()), ".cache/pyhealth/"
)


def ensure_cache_dir(path: str = BASE_CACHE_PATH) -> str:
    """Create and return a cache directory lazily and race-safely.

    Examples:
        >>> import tempfile
        >>> from pyhealth import ensure_cache_dir
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     ensure_cache_dir(tmp) == tmp
        True
    """
    os.makedirs(path, exist_ok=True)
    return path

# logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
handler = logging.StreamHandler(sys.stdout)
formatter = logging.Formatter("%(message)s")
handler.setFormatter(formatter)
logger.addHandler(handler)
# PyHealth prints through its own handler above, so don't also pass records
# to the root logger: in Jupyter/Colab (or after logging.basicConfig) the root
# logger has a handler too, and every line would print twice. To route
# PyHealth logs through your own root configuration instead, remove the
# handler and turn propagation back on:
#     logging.getLogger("pyhealth").removeHandler(pyhealth.handler)
#     logging.getLogger("pyhealth").propagate = True
logger.propagate = False

