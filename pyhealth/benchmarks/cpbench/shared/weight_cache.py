"""Share the slow, level-independent fits (weights, bandwidths) between runs."""

import hashlib
import os
import tempfile
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from pyhealth.benchmarks.cpbench.shared.reuse import charge, once


def cache_path(cache_dir, kind, settings, *arrays):
    """Path of a cached fit for these settings and inputs (None without a cache).

    Examples:
        >>> cache_path(None, "kmmcp", {}, np.zeros(2)) is None
        True
        >>> cache_path("c", "a", {"b": 1}, np.zeros(2)) == cache_path("c", "a", {"b": 1}, np.zeros(2))
        True
    """
    if cache_dir is None:
        return None
    digest = hashlib.sha256(repr(sorted(settings.items())).encode())
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(f"{array.shape}{array.dtype}".encode())
        digest.update(array.tobytes())
    return Path(cache_dir) / "cpbench" / "weights" / f"{kind}-{digest.hexdigest()[:40]}.pkl"


def solve_once(path, solve, device):
    """Compute ``solve()`` once for every run that shares ``path``, one GPU job at a time.

    Examples:
        >>> weights = solve_once(path, solve, "cuda")  # doctest: +SKIP
    """
    turn = nullcontext()
    if torch.device(device).type == "cuda" and (path is None or not path.exists()):
        card = torch.cuda.get_device_properties(device)
        name = f"pyhealth-kmm-{os.getuid()}-{getattr(card, 'uuid', device)}.lock"
        turn = FileLock(os.path.join(tempfile.gettempdir(), name))
    with turn:  # waiting for the GPU is not part of the solve's time
        value, spent, _ = once(path, solve)
    charge(spent)
    return value


def gpu_or_cpu(compute, device):
    """Call ``compute(device_name)`` on the GPU, and on the CPU if the GPU is full.

    Examples:
        >>> gpu_or_cpu(lambda name: name, "cpu")
        'cpu'
    """
    if torch.device(device).type == "cuda":
        try:
            return compute(str(device))
        except torch.cuda.OutOfMemoryError:
            pass  # others hold the GPU's memory: the CPU gives the same result
    return compute("cpu")
