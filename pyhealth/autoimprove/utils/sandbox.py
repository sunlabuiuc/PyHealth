"""The sandbox: how code a proposer wrote gets run without endangering the search.

Code, evaluation and analysis turns produce Python source written by an LLM.
This module is the only place that runs it. In plain words:

**What it is.** Not a separate environment or a container: the code runs in
the same Python (same conda env, same packages) as the improver, but in a
*child process*, a copy of Python that already has torch and PyHealth loaded.
If the code crashes, hangs or eats memory, only the child dies; the search
carries on and records the failure.

**Before it runs**, :func:`static_check` reads the code without running it and
rejects:

- imports outside :data:`ALLOWED_IMPORTS` (torch, numpy, scipy, sklearn,
  pandas, polars, pyhealth and a few standard-library modules), and the
  submodules in :data:`BLOCKED_MODULES`;
- file, shell and process access (``open``, ``os``, ``subprocess``,
  ``torch.save``/``load``, ``read_csv``...: :data:`BLOCKED_NAMES` and
  :data:`BLOCKED_ATTRIBUTES`), ``exec``/``eval``, ``_private`` and
  ``__dunder__`` attributes other than ``__init__`` and ``__name__``, and
  dunder method definitions outside ``__init__``/``__len__``/``__getitem__``/
  ``__call__``.

**While it runs** (:func:`run_sandboxed`), the child has:

- no network: on Linux with unprivileged user namespaces it moves into its
  own user and network namespace (loopback only; GPUs stay usable); on every
  platform (including macOS, Windows, Docker and Ubuntu 24.04 AppArmor where
  user namespaces are unavailable) an unremovable ``sys.addaudithook`` and
  socket guard block IPv4/IPv6/DNS/HTTP connections;
- no credentials: the environment is reduced to a minimal safe allowlist
  (never keeping keys, tokens, secrets or proxy credentials);
- restricted ``__builtins__`` inside the executed module namespace;
- a wall-clock limit (killing the entire process group), a 64 MB cap on files
  it writes, and optionally a memory cap;
- its printed output sent to a log file, never to the LLM.

**What comes back** is only plain structured data and NumPy arrays sent over a
data-only IPC protocol (never ``pickle.loads`` in the parent). Errors come
back as text, in two forms: in full for the run's log, and without the
message (which can quote a raw value) for the proposer's prompt.

**What it does not do.** The child still runs as your user and can read what
you can if a C extension bypasses Python. It stops mistakes, runaway code and
accidental file, network or credential use, not a determined attacker. With an
LLM you don't trust, run the whole improver in a container or a job that can
only see the data it needs.

Jobs start in a fraction of a second after the first, because children are
forked from a server process that imported torch and PyHealth once. As with
any ``multiprocessing`` code, a script using these turns needs an
``if __name__ == "__main__":`` guard.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import importlib
import json
import linecache
import logging
import math
import multiprocessing
import os
import pickle
import re
import signal
import socket
import struct
import sys
import threading
import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from .data import describe_error, sample_patient_ids

logger = logging.getLogger(__name__)

ALLOWED_IMPORTS = frozenset({
    "torch", "numpy", "scipy", "sklearn", "pandas", "polars", "pyhealth",
    "xgboost", "math", "statistics", "collections", "itertools", "functools",
    "operator", "typing", "dataclasses", "copy", "random", "enum", "abc",
    "warnings", "heapq", "bisect", "numbers", "string", "time",
})
"""Top-level modules generated code may import."""

BLOCKED_MODULES = (
    "torch.hub", "torch.utils.cpp_extension", "torch.package",
    "torch.distributed", "torch.multiprocessing", "torch.utils.data.datapipes",
    "numpy.ctypeslib", "numpy.f2py", "numpy.distutils", "sklearn.datasets",
    "pandas.io", "scipy.io", "pyhealth.autoimprove",
)
"""Submodules of allowed packages that read, write or fetch data, or start
processes."""

BLOCKED_NAMES = frozenset({
    "open", "exec", "eval", "compile", "__import__", "globals", "locals",
    "vars", "input", "breakpoint", "memoryview", "help", "exit", "quit",
})
"""Builtins generated code may not call or refer to."""

_ATTR_FUNCS = frozenset({"getattr", "setattr", "delattr", "hasattr"})

BLOCKED_ATTRIBUTES = frozenset({
    "load", "save", "savez", "savez_compressed", "loadtxt", "savetxt",
    "genfromtxt", "fromfile", "tofile", "memmap", "DataSource", "to_csv",
    "to_pickle", "to_parquet", "to_json", "to_excel", "to_sql", "to_hdf",
    "to_feather", "to_html", "to_markdown", "read_csv", "read_pickle",
    "read_parquet", "read_json", "read_excel", "read_sql", "read_hdf",
    "read_feather", "read_table", "read_fwf", "read_html", "read_xml",
    "HDFStore", "write_csv", "write_parquet", "write_json", "write_ndjson",
    "write_ipc", "read_ndjson", "read_ipc", "scan_csv", "scan_parquet",
    "system", "popen", "spawn", "fork", "load_library", "dlopen", "hub",
    "cpp_extension", "save_model", "load_model", "save_raw", "load_config",
    "dump", "dumps_model", "sys", "os", "io", "builtins",
    "attrgetter", "methodcaller", "Formatter", "format_map", "multiprocessing",
    "distributed", "package", "ctypeslib", "f2py", "distutils",
    "autoimprove",
})
"""Attribute names that read or write files, expose internals, or start
processes on any object."""

ALLOWED_DUNDERS = frozenset({"__init__", "__name__"})
ALLOWED_DUNDER_DEFS = frozenset({
    "__init__", "__len__", "__getitem__", "__call__",
})

_SECRET = re.compile(
    r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH|PROXY|COOKIE|BEARER|"
    r"PRIVATE|CERT|KUBECONFIG|DATABASE_URL|POSTGRES|REDIS_URL|PGPASS",
    re.IGNORECASE,
)

_SAFE_ENV_EXACT = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "TMPDIR", "TEMP", "TMP", "LANG", "TZ",
    "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "NUMBER_OF_PROCESSORS",
    "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
    "CUDA_HOME", "CUDA_PATH", "CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS",
    "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH",
    "PYTHONPATH", "PYTHONHOME", "PYTHONUTF8", "VIRTUAL_ENV", "CONDA_PREFIX",
    "CONDA_DEFAULT_ENV", "TORCH_HOME", "XDG_CACHE_HOME", "PYTORCH_ENABLE_MPS_FALLBACK",
})
_SAFE_ENV_PREFIXES = ("LC_", "CUDA_", "NCCL_", "TORCH_", "OMP_", "MKL_")

_PRELOAD: list[str] = [
    "numpy", "torch", "pyhealth.datasets", "pyhealth.models",
    "pyhealth.trainer", "pyhealth.metrics",
    "pyhealth.autoimprove.utils.sandbox",
]

_CONTEXT = None
_CONTEXT_LOCK = threading.Lock()

_NETWORK_ISOLATED = False
"""In a child: whether Linux user+network namespace isolation succeeded."""

_NETWORK_BLOCKED = False
"""In a child: whether Python-level network blocking is active."""

_WARNED_NO_USERNS = False

MAX_IPC_BYTES = 256 * 1024 * 1024
"""Maximum size of a child-to-parent IPC payload (256 MB)."""

_NETWORK_AUDIT_ALWAYS_BLOCK = frozenset({
    "socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr",
    "socket.getnameinfo", "socket.sethostname", "urllib.Request",
    "ftplib.connect", "smtplib.connect", "http.client.connect",
    "imaplib.open", "poplib.connect", "telnetlib.open", "webbrowser.open",
})
_NETWORK_AUDIT_SOCK_EVENTS = frozenset({
    "socket.connect", "socket.connect_ex", "socket.bind",
    "socket.sendto", "socket.sendmsg",
})


def register_preload(module_name: str) -> None:
    """Registers a module to preload into the forkserver before it starts.

    Examples:
        >>> register_preload("math")
    """
    with _CONTEXT_LOCK:
        if module_name not in _PRELOAD:
            _PRELOAD.append(module_name)
            if _CONTEXT is not None:
                logger.debug(
                    "register_preload(%r) called after sandbox forkserver started",
                    module_name,
                )


class ContractError(ValueError):
    """Generated code broke its contract, found by a harness check.

    Its message is written by the harness and never quotes data, so unlike
    other errors it is shown to the proposer in full.

    Examples:
        >>> str(ContractError("build_and_train must return a BaseModel"))
        'build_and_train must return a BaseModel'
    """


class SandboxError(RuntimeError):
    """Generated code failed in its process.

    Args:
        full: The error with its message, for the run's log.
        brief: The error without its message (which can quote a raw value
            from a sample), for a proposer's prompt.

    Examples:
        >>> e = SandboxError("ValueError: bad value 7 at x.py:3", "ValueError at x.py:3")
        >>> e.brief
        'ValueError at x.py:3'
    """

    def __init__(self, full: str, brief: str):
        super().__init__(full)
        self.full = full
        self.brief = brief


def _is_blocked_module(name: str) -> bool:
    root = name.split(".")[0]
    blocked = any(name == m or name.startswith(m + ".") for m in BLOCKED_MODULES)
    return root not in ALLOWED_IMPORTS or blocked


def _is_bad_attribute(name: str) -> str | None:
    if name.startswith("_") and name not in ALLOWED_DUNDERS:
        return f"attribute {name} is not allowed"
    if name in BLOCKED_ATTRIBUTES:
        return f".{name} is not allowed"
    return None


def static_check(code: str, entry: str) -> list[str]:
    """Problems that stop ``code`` from running; empty if it may run.

    The code must parse, define a function ``entry`` at module level, import
    only from :data:`ALLOWED_IMPORTS` (and none of :data:`BLOCKED_MODULES`),
    and use none of :data:`BLOCKED_NAMES`, :data:`BLOCKED_ATTRIBUTES`,
    private/dunder attributes other than ``__init__`` and ``__name__``, or
    disallowed dunder method definitions. ``getattr``, ``setattr``,
    ``delattr`` and ``hasattr`` may only be called directly with a literal
    attribute name that passes the same check.

    Examples:
        >>> static_check("import os\\ndef evaluate(y, p, info):\\n    return {}", "evaluate")
        ['line 1: import of os is not allowed']
        >>> static_check("import numpy as np\\ndef evaluate(y, p, info):\\n    return {}", "evaluate")
        []
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"line {e.lineno}: syntax error: {e.msg}"]
    problems: list[str] = []

    def bad_module(name: str, line: int) -> None:
        if _is_blocked_module(name):
            problems.append(f"line {line}: import of {name} is not allowed")

    def bad_attribute(name: str, line: int) -> None:
        reason = _is_bad_attribute(name)
        if reason is not None:
            problems.append(f"line {line}: {reason}")

    # Track direct attr-helper call targets and imported module aliases.
    vetted_attr_calls: set[int] = set()
    aliases: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _ATTR_FUNCS
        ):
            vetted_attr_calls.add(id(node.func))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name.split(".")[0]
                aliases.setdefault(local, set()).add(
                    alias.name if alias.asname else local
                )
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            for alias in node.names:
                if alias.name != "*":
                    local = alias.asname or alias.name
                    aliases.setdefault(local, set()).add(
                        f"{node.module}.{alias.name}"
                    )

    def dotted_paths(expr: ast.AST) -> list[str]:
        parts: list[str] = []
        cur = expr
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name) and cur.id in aliases:
            suffix = ".".join(reversed(parts))
            return [
                f"{base}.{suffix}" if suffix else base
                for base in sorted(aliases[cur.id])
            ]
        return []

    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Import):
            for alias in node.names:
                bad_module(alias.name, line)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                problems.append(f"line {line}: relative imports are not allowed")
                continue
            if node.module == "__future__" and all(
                a.name == "annotations" for a in node.names
            ):
                continue
            bad_module(node.module or "", line)
            for alias in node.names:
                if alias.name == "*":
                    problems.append(f"line {line}: import * is not allowed")
                else:
                    bad_module(f"{node.module}.{alias.name}", line)
                    bad_attribute(alias.name, line)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.name.startswith("__")
                and node.name.endswith("__")
                and node.name not in ALLOWED_DUNDER_DEFS
            ):
                problems.append(
                    f"line {line}: defining {node.name} is not allowed"
                )
        elif isinstance(node, ast.Name):
            dunder = (
                node.id.startswith("__")
                and node.id.endswith("__")
                and node.id not in ALLOWED_DUNDERS
            )
            if node.id in BLOCKED_NAMES or dunder:
                problems.append(f"line {line}: {node.id} is not allowed")
            elif node.id in _ATTR_FUNCS and id(node) not in vetted_attr_calls:
                problems.append(
                    f"line {line}: {node.id} may only be called directly with a "
                    "literal attribute name"
                )
        elif isinstance(node, ast.Attribute):
            bad_attribute(node.attr, line)
            for resolved in dotted_paths(node):
                if _is_blocked_module(resolved):
                    problems.append(f"line {line}: access to {resolved} is not allowed")
        elif isinstance(node, ast.MatchClass):
            for attr in node.kwd_attrs:
                bad_attribute(attr, line)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _ATTR_FUNCS:
                if (
                    node.keywords
                    or len(node.args) < 2
                    or not (
                        isinstance(node.args[1], ast.Constant)
                        and isinstance(node.args[1].value, str)
                    )
                ):
                    problems.append(
                        f"line {line}: {node.func.id} needs a literal attribute name"
                    )
                else:
                    bad_attribute(node.args[1].value, line)
                    for base_path in dotted_paths(node.args[0]):
                        target = f"{base_path}.{node.args[1].value}"
                        if _is_blocked_module(target):
                            problems.append(
                                f"line {line}: access to {target} is not allowed"
                            )
            elif (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "format"
            ):
                if (
                    isinstance(node.func.value, ast.Constant)
                    and isinstance(node.func.value.value, str)
                ):
                    if re.search(r"\{[^}:!]*(\.|\[)", node.func.value.value):
                        problems.append(
                            f"line {line}: attribute/index traversal in "
                            "str.format is not allowed"
                        )
                else:
                    problems.append(
                        f"line {line}: str.format needs a literal format string"
                    )
    if not any(isinstance(n, ast.FunctionDef) and n.name == entry for n in tree.body):
        problems.append(
            f"the code must define a function {entry}(...) at module level"
        )
    return sorted(set(problems), key=lambda p: (_line_of(p), p))


def _line_of(problem: str) -> int:
    match = re.match(r"line (\d+):", problem)
    return int(match.group(1)) if match else 10**9


def check_or_raise(code: str, entry: str) -> None:
    """Raises ``ValueError`` listing every problem :func:`static_check` finds.

    Examples:
        >>> check_or_raise("import os", "build_and_train")  # doctest: +SKIP
        Traceback (most recent call last):
        ValueError: line 1: import of os is not allowed; ...
    """
    problems = static_check(code, entry)
    if problems:
        raise ValueError(
            "the code was rejected before running: " + "; ".join(problems)
        )


def _safe_builtins() -> dict[str, Any]:
    """Restricted ``__builtins__`` dict injected into generated-code modules."""
    safe = {
        k: v for k, v in builtins.__dict__.items()
        if k not in BLOCKED_NAMES and k not in _ATTR_FUNCS and k != "type"
    }

    def _safe_import(
        name: str,
        globals_: Any = None,
        locals_: Any = None,
        fromlist: Sequence[str] = (),
        level: int = 0,
    ) -> Any:
        if level:
            raise ImportError("relative imports are not allowed")
        if name == "__future__" and tuple(fromlist) == ("annotations",):
            return builtins.__import__(name, globals_, locals_, fromlist, 0)
        if _is_blocked_module(name):
            raise ImportError(f"import of {name} is not allowed")
        for attr in fromlist or ():
            if attr == "*":
                raise ImportError("import * is not allowed")
            if _is_blocked_module(f"{name}.{attr}") or _is_bad_attribute(attr):
                raise ImportError(f"import of {name}.{attr} is not allowed")
        return builtins.__import__(name, globals_, locals_, fromlist, 0)

    def _check_attr_arg(attr: Any) -> str:
        if not isinstance(attr, str):
            raise TypeError("attribute name must be a string")
        reason = _is_bad_attribute(attr)
        if reason is not None:
            raise PermissionError(reason)
        return attr

    def _safe_getattr(obj: Any, attr: str, *default: Any) -> Any:
        return builtins.getattr(obj, _check_attr_arg(attr), *default)

    def _safe_hasattr(obj: Any, attr: str) -> bool:
        return builtins.hasattr(obj, _check_attr_arg(attr))

    def _safe_setattr(obj: Any, attr: str, value: Any) -> None:
        builtins.setattr(obj, _check_attr_arg(attr), value)

    def _safe_delattr(obj: Any, attr: str) -> None:
        builtins.delattr(obj, _check_attr_arg(attr))

    class _SafeTypeMeta(builtins.type):
        def __call__(cls, *args: Any, **kwargs: Any) -> builtins.type:
            if len(args) != 1 or kwargs:
                raise TypeError("only 1-argument type(obj) is allowed")
            return builtins.type(args[0])

        def __instancecheck__(cls, instance: Any) -> bool:
            return isinstance(instance, builtins.type)

        def __subclasscheck__(cls, subclass: Any) -> bool:
            return subclass is cls or issubclass(subclass, builtins.type)

        def __getitem__(cls, item: Any) -> Any:
            return builtins.type[item]

    class _SafeType(metaclass=_SafeTypeMeta):
        pass

    safe["__import__"] = _safe_import
    safe["getattr"] = _safe_getattr
    safe["hasattr"] = _safe_hasattr
    safe["setattr"] = _safe_setattr
    safe["delattr"] = _safe_delattr
    safe["type"] = _SafeType
    return safe


# ---- safe data-only IPC (never pickle.loads in the parent) ------------------
def _encode_ipc(value: Any) -> bytes:
    """Encodes plain data and NumPy arrays into a pickle-free byte payload."""
    chunks: list[bytes] = []

    def pack(obj: Any) -> Any:
        if obj is None or isinstance(obj, (bool, int, str)):
            return obj
        if isinstance(obj, np.generic):
            return pack(obj.item())
        if isinstance(obj, float):
            if math.isnan(obj):
                return {"__ipc__": "float", "v": "nan"}
            if math.isinf(obj):
                return {"__ipc__": "float", "v": "inf" if obj > 0 else "-inf"}
            return obj
        if isinstance(obj, bytes):
            idx = len(chunks)
            chunks.append(obj)
            return {"__ipc__": "bytes", "i": idx}
        if isinstance(obj, list):
            return [pack(x) for x in obj]
        if isinstance(obj, tuple):
            return {"__ipc__": "tuple", "v": [pack(x) for x in obj]}
        if isinstance(obj, dict):
            return {"__ipc__": "dict", "v": [[pack(k), pack(v)] for k, v in obj.items()]}
        if isinstance(obj, np.ndarray):
            if obj.dtype == object:
                return {
                    "__ipc__": "obj_array",
                    "shape": list(obj.shape),
                    "v": [pack(x) for x in obj.ravel().tolist()],
                }
            if obj.dtype.hasobject:
                raise TypeError(
                    "sandbox runner returned structured ndarray containing Python objects"
                )
            arr = np.ascontiguousarray(obj)
            idx = len(chunks)
            chunks.append(arr.tobytes())
            return {
                "__ipc__": "ndarray",
                "dtype": arr.dtype.str,
                "shape": list(arr.shape),
                "i": idx,
            }
        raise TypeError(
            f"sandbox runner returned unsupported IPC type {type(obj).__name__}"
        )

    header = json.dumps(
        {"v": pack(value), "sizes": [len(c) for c in chunks]},
        allow_nan=False,
    ).encode("utf-8")
    return struct.pack(">I", len(header)) + header + b"".join(chunks)


def _decode_ipc(blob: bytes) -> Any:
    """Decodes a byte payload produced by :func:`_encode_ipc` without pickle."""
    if len(blob) < 4:
        raise ValueError("truncated IPC payload")
    (header_len,) = struct.unpack(">I", blob[:4])
    offset = 4 + header_len
    if offset > len(blob):
        raise ValueError("truncated IPC header")
    meta = json.loads(blob[4:offset].decode("utf-8"))
    sizes = meta["sizes"]
    chunks: list[memoryview] = []
    view = memoryview(blob)
    pos = offset
    for sz in sizes:
        if sz < 0 or pos + sz > len(blob):
            raise ValueError("truncated IPC array chunk")
        chunks.append(view[pos:pos + sz])
        pos += sz

    def unpack(obj: Any) -> Any:
        if obj is None or isinstance(obj, (bool, int, float, str)):
            return obj
        if isinstance(obj, list):
            return [unpack(x) for x in obj]
        if isinstance(obj, dict):
            tag = obj.get("__ipc__")
            if tag == "float":
                return float(obj["v"])
            if tag == "bytes":
                return bytes(chunks[obj["i"]])
            if tag == "tuple":
                return tuple(unpack(x) for x in obj["v"])
            if tag == "dict":
                return {unpack(k): unpack(v) for k, v in obj["v"]}
            if tag == "ndarray":
                dtype = np.dtype(obj["dtype"])
                if dtype.hasobject:
                    raise ValueError("object dtype not allowed in raw ndarray")
                shape = tuple(int(d) for d in obj["shape"])
                return np.frombuffer(chunks[obj["i"]], dtype=dtype).reshape(shape).copy()
            if tag == "obj_array":
                shape = tuple(int(d) for d in obj["shape"])
                items = [unpack(x) for x in obj["v"]]
                out = np.empty(len(items), dtype=object)
                out[:] = items
                return out.reshape(shape)
            raise ValueError(f"unknown IPC tag: {tag!r}")
        raise ValueError(f"unexpected IPC value: {type(obj).__name__}")

    return unpack(meta["v"])


def _context():
    global _CONTEXT
    with _CONTEXT_LOCK:
        if _CONTEXT is None:
            methods = multiprocessing.get_all_start_methods()
            method = "forkserver" if "forkserver" in methods else "spawn"
            ctx = multiprocessing.get_context(method)
            if method == "forkserver":
                ctx.set_forkserver_preload(list(_PRELOAD))
            _CONTEXT = ctx
        return _CONTEXT


def _kill_tree(process: multiprocessing.Process) -> None:
    """Terminates ``process`` and its POSIX process group, then reaps it."""
    pid = process.pid
    if pid is not None and os.name == "posix":
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(pid, signal.SIGKILL)
    with contextlib.suppress(OSError):
        if process.is_alive():
            process.kill()
    with contextlib.suppress(OSError):
        process.join(5)


def _exit_reason(exitcode: int | None) -> str:
    if exitcode is None:
        return "the code's process died unexpectedly"
    if os.name == "posix" and exitcode < 0:
        sig = -exitcode
        if hasattr(signal, "SIGXFSZ") and sig == signal.SIGXFSZ:
            return (
                f"the code's process died (exit code {exitcode}, SIGXFSZ): "
                "exceeded the 64 MB file size limit"
            )
        if sig == signal.SIGKILL:
            return (
                f"the code's process was killed (exit code {exitcode}, SIGKILL): "
                "it may have run out of memory"
            )
    return (
        f"the code's process died (exit code {exitcode}); "
        "it may have run out of memory"
    )


def run_sandboxed(
    code: str,
    runner: str,
    payload: dict[str, Any],
    timeout: float = 600.0,
    log_path: str | None = None,
    memory_gb: float | None = None,
    label: str = "generated",
    isolate_sandbox: bool = True,
    require_network_isolation: bool = False,
) -> Any:
    """Runs ``code`` in a child process and returns what ``runner`` returns.

    The child executes ``code`` as a fresh module, then calls the function
    named by ``runner`` (``"package.module:function"``) with the module's
    namespace and ``payload``. When ``isolate_sandbox`` is ``True`` (the
    default), the child runs with a minimal environment, network isolation /
    blocking, restricted ``__builtins__``, file-size and optional memory caps.
    When ``code`` is non-empty, callers should also run :func:`static_check`
    first; ``run_sandboxed`` enforces data-only IPC so the parent never calls
    ``pickle.loads`` on untrusted child output.

    Args:
        code: The generated source (or ``""`` for a trusted worker job).
        runner: Import path of the harness function that uses the module,
            e.g. ``"pyhealth.autoimprove.evaluation.training:run_code_trial"``.
        payload: Arguments for the runner; must pickle.
        timeout: Seconds before the child process group is killed.
        log_path: File for the child's stdout and stderr; discarded if None.
        memory_gb: Address-space limit for the child (CPU runs; CUDA reserves
            far more address space than it uses, so leave this unset on GPU).
        label: Name of the code in tracebacks, e.g. ``"trial_12"``.
        isolate_sandbox: Apply sandbox restrictions (env allowlist, network
            blocking, rlimits, restricted builtins). Set ``False`` only for
            trusted built-in worker jobs with ``code == ""``.
        require_network_isolation: If ``True``, raise :class:`SandboxError`
            when Linux kernel network namespaces cannot be established.

    Raises:
        SandboxError: If the code raised, the child died, or it timed out.

    Examples:
        >>> run_sandboxed(code, "pyhealth.autoimprove.evaluation.guardrails:run_evaluation",
        ...               payload, timeout=60)  # doctest: +SKIP
    """
    global _WARNED_NO_USERNS
    if not isolate_sandbox and code.strip():
        raise ValueError("isolate_sandbox=False is only allowed when code is empty")
    ctx = _context()
    receive, send = ctx.Pipe(duplex=False)
    # Plain pickle copies tensors' bytes. multiprocessing's own pickler would
    # share each tensor's memory through a file descriptor, and a process can
    # be handed only a few hundred of those.
    blob = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    process = ctx.Process(
        target=_child,
        args=(
            code, runner, blob, send, log_path, memory_gb, label,
            isolate_sandbox, require_network_isolation,
        ),
        daemon=False,
    )
    start = time.perf_counter()
    process.start()
    send.close()
    try:
        if not receive.poll(timeout):
            _kill_tree(process)
            text = (
                f"TimeoutError: the code ran longer than {timeout:.0f}s "
                "and was stopped"
            )
            raise SandboxError(text, text)
        try:
            raw = receive.recv_bytes(MAX_IPC_BYTES)
        except EOFError:
            process.join(5)
            text = f"ProcessExit: {_exit_reason(process.exitcode)}"
            raise SandboxError(text, text) from None
        except OSError as e:
            _kill_tree(process)
            text = f"SandboxIPCError: {e}"
            raise SandboxError(text, "SandboxIPCError") from None
    finally:
        receive.close()
        if process.is_alive():
            process.join(5)
            if process.is_alive():
                _kill_tree(process)
    logger.debug("%s ran in %.1fs", label, time.perf_counter() - start)
    try:
        status, *rest = _decode_ipc(raw)
    except Exception as e:  # noqa: BLE001
        text = f"SandboxIPCError: {e}"
        raise SandboxError(text, "SandboxIPCError") from None
    if status == "error":
        raise SandboxError(*rest)
    value, kernel_isolated = rest[0], bool(rest[1]) if len(rest) > 1 else True
    if isolate_sandbox and not kernel_isolated and not _WARNED_NO_USERNS:
        _WARNED_NO_USERNS = True
        logger.warning(
            "Kernel network namespaces (Linux unshare) are unavailable on this "
            "platform; Python-level network blocking (audit hook + socket "
            "guard) is active instead. Set code.require_network_isolation=true "
            "to require kernel-level isolation."
        )
    return value


def _child(
    code: str,
    runner: str,
    blob: bytes,
    send: Any,
    log_path: str | None,
    memory_gb: float | None,
    label: str,
    isolate_sandbox: bool,
    require_network_isolation: bool,
) -> None:
    """The child process: limits, then the module, then the runner."""
    try:
        _limit(log_path, memory_gb, isolate_sandbox, require_network_isolation)
        payload = pickle.loads(blob)
        filename = f"<{label}>"
        linecache.cache[filename] = (
            len(code), None, code.splitlines(True), filename,
        )
        namespace: dict[str, Any] = {"__name__": label}
        if isolate_sandbox and code.strip():
            namespace["__builtins__"] = _safe_builtins()
        if code.strip():
            exec(compile(code, filename, "exec"), namespace)  # noqa: S102
        module, _, function = runner.partition(":")
        result = getattr(importlib.import_module(module), function)(
            namespace, payload
        )
        send.send_bytes(_encode_ipc(("ok", result, _NETWORK_ISOLATED)))
    except BaseException as e:  # noqa: BLE001 - every failure is reported
        if isinstance(e, ContractError):
            clean = " ".join(str(e).splitlines())[:300]
            brief = f"ContractError: {clean}"
        else:
            brief = describe_error(e, message=False)
        with contextlib.suppress(Exception):  # e.g. the pipe is gone
            send.send_bytes(_encode_ipc(("error", describe_error(e), brief)))
    finally:
        send.close()


def _sanitize_env() -> None:
    """Reduces ``os.environ`` to a minimal allowlist with no credentials."""
    for name in list(os.environ):
        allowed = name in _SAFE_ENV_EXACT or name.startswith(_SAFE_ENV_PREFIXES)
        if not allowed or _SECRET.search(name):
            del os.environ[name]


def _current_vmsize_bytes() -> int | None:
    """Returns this process's current virtual address space on Linux, else None."""
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmSize:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except (OSError, ValueError):
        return None
    return None


def _limit(
    log_path: str | None,
    memory_gb: float | None,
    isolate_sandbox: bool = True,
    require_network_isolation: bool = False,
) -> None:
    if os.name == "posix":
        with contextlib.suppress(OSError):
            os.setsid()
    if isolate_sandbox:
        _sanitize_env()
        _isolate_network(require_network_isolation=require_network_isolation)
    target = log_path or os.devnull
    if log_path:
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    sys.stdout.flush()
    sys.stderr.flush()
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)
    if isolate_sandbox:
        try:
            import resource

            mb = 1 << 20
            resource.setrlimit(resource.RLIMIT_FSIZE, (64 * mb, 64 * mb))
            if memory_gb:
                # Preloaded torch/CUDA already maps several GiB of virtual
                # address space; apply memory_gb as additional headroom above
                # the child's current VmSize so legitimate numpy allocations
                # succeed while runaway allocations still hit MemoryError.
                budget = int(memory_gb * (1 << 30))
                current = _current_vmsize_bytes()
                if current is not None:
                    limit = current + budget
                    _, hard = resource.getrlimit(resource.RLIMIT_AS)
                    if hard != resource.RLIM_INFINITY:
                        limit = min(limit, hard)
                    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        except (ImportError, ValueError, OSError):  # not on this platform
            pass


def _network_audit_hook(event: str, args: tuple[Any, ...]) -> None:
    """Unremovable Python audit hook blocking IPv4/IPv6/DNS/HTTP network I/O."""
    if event in _NETWORK_AUDIT_ALWAYS_BLOCK:
        raise PermissionError(
            f"network access ({event}) is disabled in the sandbox"
        )
    if event in _NETWORK_AUDIT_SOCK_EVENTS:
        sock = args[0] if args else None
        unix_family = getattr(socket, "AF_UNIX", None)
        family = getattr(sock, "family", None)
        if unix_family is None or family != unix_family:
            raise PermissionError(
                f"network access ({event}) is disabled in the sandbox"
            )


def _install_network_hook() -> None:
    """Installs cross-platform Python-level network blocking (all OSes)."""
    global _NETWORK_BLOCKED
    if _NETWORK_BLOCKED:
        return
    unix_family = getattr(socket, "AF_UNIX", None)
    orig_socket = socket.socket

    class _NoNetworkSocket(orig_socket):
        def __init__(self, family=-1, type=-1, proto=-1, fileno=None):
            if fileno is None and (unix_family is None or family != unix_family):
                raise PermissionError(
                    "network sockets are disabled in the sandbox"
                )
            super().__init__(family, type, proto, fileno)

    def _blocked_create_connection(*args: Any, **kwargs: Any) -> Any:
        raise PermissionError("network connections are disabled in the sandbox")

    socket.socket = _NoNetworkSocket  # type: ignore[misc]
    socket.create_connection = _blocked_create_connection  # type: ignore[assignment]
    sys.addaudithook(_network_audit_hook)
    _NETWORK_BLOCKED = True


def _isolate_network(require_network_isolation: bool = False) -> None:
    """Blocks network access for this child process on all platforms.

    On Linux with unprivileged user namespaces, moves the process into a new
    user and network namespace (loopback only; GPUs stay usable). On every
    platform (macOS, Windows, Docker, Ubuntu 24.04 AppArmor, and as defense
    in depth on Linux), also installs an unremovable ``sys.addaudithook`` and
    socket guard that block IPv4/IPv6/DNS/HTTP network connections.
    """
    global _NETWORK_ISOLATED
    flags = getattr(os, "CLONE_NEWUSER", 0) | getattr(os, "CLONE_NEWNET", 0)
    if flags and hasattr(os, "unshare"):
        try:
            os.unshare(flags)
            _NETWORK_ISOLATED = True
        except OSError:  # namespaces not allowed here
            pass
    if require_network_isolation and not _NETWORK_ISOLATED:
        raise ContractError(
            "kernel network isolation (Linux unshare) is required but "
            "unavailable on this platform"
        )
    _install_network_hook()


def _network_probe(namespace: dict[str, Any], payload: dict[str, Any]) -> dict:
    """Runner reporting the child's isolation, for tests."""
    interfaces: list[str] = []
    if hasattr(socket, "if_nameindex"):
        with contextlib.suppress(OSError):
            interfaces = sorted(name for _, name in socket.if_nameindex())
    dns_blocked = False
    try:
        socket.getaddrinfo("example.com", 80)
    except PermissionError:
        dns_blocked = True
    except OSError:
        dns_blocked = True
    connect_blocked = False
    try:
        socket.create_connection(("127.0.0.1", 80), timeout=0.1)
    except PermissionError:
        connect_blocked = True
    except OSError:
        connect_blocked = True
    return {
        "isolated": _NETWORK_ISOLATED,
        "blocked": _NETWORK_BLOCKED,
        "interfaces": interfaces,
        "dns_blocked": dns_blocked,
        "connect_blocked": connect_blocked,
    }


def _noop(namespace: dict[str, Any], payload: dict[str, Any]) -> int:
    return 1


__all__ = [
    "ALLOWED_DUNDERS",
    "ALLOWED_DUNDER_DEFS",
    "ALLOWED_IMPORTS",
    "BLOCKED_ATTRIBUTES",
    "BLOCKED_MODULES",
    "BLOCKED_NAMES",
    "MAX_IPC_BYTES",
    "ContractError",
    "SandboxError",
    "check_or_raise",
    "register_preload",
    "run_sandboxed",
    "sample_patient_ids",
    "static_check",
]
