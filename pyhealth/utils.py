import contextlib
import functools
import json
import os
import pickle
import random
import shutil
import sys
import urllib.request
import warnings

import numpy as np
import torch

_INTERNAL_PREFIXES = (
    os.path.dirname(os.path.abspath(__file__)) + os.sep,
    os.path.dirname(os.path.abspath(torch.__file__)) + os.sep,
)


def _warn_user(message: str, category: type[Warning] = UserWarning) -> None:
    """Warns at the first frame outside PyHealth and PyTorch: the user's code.

    A fixed ``stacklevel`` points at library internals when the warning is
    raised inside ``forward()`` (called through ``nn.Module.__call__``) or in a
    base class's ``__init__`` reached through ``super()``.
    """
    frame = sys._getframe(1)
    level = 2
    while frame is not None and frame.f_code.co_filename.startswith(
        _INTERNAL_PREFIXES
    ):
        frame = frame.f_back
        level += 1
    warnings.warn(message, category, stacklevel=level)


def download_file(url: str, path: str, timeout: float = 60.0) -> str:
    """Downloads ``url`` to ``path`` without leaving a partial file behind.

    The file is written to ``path + ".part"`` and moved into place only after
    the whole response has been read, so an interrupted download never
    produces a truncated file that later calls would mistake for a valid
    cache. ``timeout`` (seconds) applies to connecting and to each read.

    Args:
        url: The URL to download.
        path: Destination file path.
        timeout: Socket timeout in seconds. Default is 60.

    Returns:
        ``path``.

    Examples:
        >>> from pyhealth.utils import download_file
        >>> download_file(  # doctest: +SKIP
        ...     "https://storage.googleapis.com/pyhealth/resource/ICD9CM.csv",
        ...     "/tmp/ICD9CM.csv",
        ... )
        '/tmp/ICD9CM.csv'
    """
    path = str(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    part = path + ".part"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response, open(
            part, "wb"
        ) as f:
            shutil.copyfileobj(response, f)
            expected = response.headers.get("Content-Length")
            received = f.tell()
        # A dropped connection ends the read early without raising.
        if expected is not None and received != int(expected):
            raise OSError(
                f"Incomplete download of {url}: got {received} of {expected} bytes"
            )
        os.replace(part, path)
    finally:
        if os.path.exists(part):
            os.remove(part)
    return path


def set_seed(seed):
    """Seeds Python's ``random``, NumPy and PyTorch (CPU and CUDA).

    This is the only place PyHealth seeds the global random generators, and
    only when you call it. ``torch.manual_seed(seed)`` alone is also enough
    for reproducible PyHealth training on CPU: shuffling loaders draw their
    seed from torch's generator (see :func:`~pyhealth.datasets.get_dataloader`).

    On CUDA this also sets ``torch.backends.cudnn.deterministic = True`` and
    ``torch.backends.cudnn.benchmark = False``, which apply to the whole
    process. For bit-identical GPU runs you may additionally need
    ``torch.use_deterministic_algorithms(True)`` and the environment variable
    ``CUBLAS_WORKSPACE_CONFIG=:4096:8``.

    ``PYTHONHASHSEED`` is set in ``os.environ``; it does not change string
    hashing in the running interpreter, only in subprocesses started
    afterwards (such as ``set_task`` workers).

    Args:
        seed: The seed.

    Examples:
        >>> import random
        >>> from pyhealth.utils import set_seed
        >>> set_seed(0); a = random.random()
        >>> set_seed(0); b = random.random()
        >>> a == b
        True
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


@contextlib.contextmanager
def preserve_rng_state():
    """Restores the global random states after the block, whatever it did.

    Saves and restores Python's ``random``, NumPy's legacy global generator,
    PyTorch's CPU generator and, if CUDA is initialized, every CUDA
    generator. PyHealth wraps cache writes in it because litdata reseeds
    the global generators while writing, which would otherwise silently
    replace the caller's seed.

    Examples:
        >>> import random
        >>> from pyhealth.utils import preserve_rng_state
        >>> random.seed(1); state = random.getstate()
        >>> with preserve_rng_state():
        ...     random.seed(42)
        >>> random.getstate() == state
        True
    """
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = (
        torch.cuda.get_rng_state_all()
        if torch.cuda.is_available() and torch.cuda.is_initialized()
        else None
    )
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def _seeded_by(attribute: str):
    """Method decorator: seed torch from ``self.<attribute>`` for the call only.

    If the attribute is None the method runs unchanged; otherwise torch is
    seeded inside :func:`preserve_rng_state`, so the call is reproducible and
    the caller's global random state is left as it was.
    """

    def decorator(method):
        @functools.wraps(method)
        def wrapper(self, *args, **kwargs):
            seed = getattr(self, attribute, None)
            if seed is None:
                return method(self, *args, **kwargs)
            with preserve_rng_state():
                torch.manual_seed(seed)
                return method(self, *args, **kwargs)

        return wrapper

    return decorator


def create_directory(directory):
    """Create ``directory`` (and any missing parents) if it does not exist.

    Examples:
        >>> import os, tempfile
        >>> from pyhealth.utils import create_directory
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     target = os.path.join(tmp, "nested", "dir")
        ...     create_directory(target)
        ...     os.path.isdir(target)
        True
    """
    os.makedirs(directory, exist_ok=True)


def load_pickle(filename):
    with open(filename, "rb") as f:
        return pickle.load(f)


def save_pickle(data, filename):
    """Serialize ``data`` to ``filename`` using pickle, creating parents lazily.

    Examples:
        >>> import os, tempfile
        >>> from pyhealth.utils import load_pickle, save_pickle
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     path = os.path.join(tmp, "sub", "data.pkl")
        ...     save_pickle({"a": 1}, path)
        ...     load_pickle(path)
        {'a': 1}
    """
    parent = os.path.dirname(str(filename))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(filename, "wb") as f:
        pickle.dump(data, f)


def load_json(filename):
    with open(filename, "r") as f:
        return json.load(f)


def save_json(data, filename):
    with open(filename, "w") as f:
        json.dump(data, f)

@contextlib.contextmanager
def set_env(**environ):
    """
    Temporarily set the process environment variables.

    >>> with set_env(PLUGINS_DIR='test/plugins'):
    ...   "PLUGINS_DIR" in os.environ
    True

    >>> "PLUGINS_DIR" in os.environ
    False

    :type environ: dict[str, unicode]
    :param environ: Environment variables to set
    """
    old_environ = dict(os.environ)
    os.environ.update(environ)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(old_environ)