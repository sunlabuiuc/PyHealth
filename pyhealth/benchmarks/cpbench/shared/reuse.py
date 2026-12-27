"""Work shared between runs.

Some work done for a method depends only on inputs that many runs share, such as
weights that do not depend on the level. It is computed once and saved, and every
later run reads it.

Saved values are read with ``pickle``, which can run code: point ``cache_dir`` only at
a folder you trust, as for model checkpoints.
"""

from __future__ import annotations

import os
import pickle
import time
from pathlib import Path

from filelock import FileLock


def once(path: Path | None, compute):
    """``compute()``, saved at ``path`` and reused.

    Returns ``(value, seconds, reused)``: how long computing it took, then or now.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     first = once(Path(folder) / "value.pkl", lambda: 1)
        ...     second = once(Path(folder) / "value.pkl", lambda: 2)
        >>> first[0], second[0], first[2], second[2], first[1] == second[1]
        (1, 1, False, True, True)
    """
    if path is None:
        start = time.perf_counter()
        value = compute()
        return value, time.perf_counter() - start, False
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock"):
        if path.exists():
            with open(path, "rb") as file:
                value, spent = pickle.load(file)
            return value, spent, True
        start = time.perf_counter()
        value = compute()
        spent = time.perf_counter() - start
        pending = path.with_suffix(".tmp")
        with open(pending, "wb") as file:
            pickle.dump((value, spent), file)
        os.replace(pending, path)
    return value, spent, False
