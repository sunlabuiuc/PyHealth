"""Where a run lives on disk: everything under ``run_dir``.

A :class:`RunStore` is the only code that knows the layout of a run directory:

==========================  =================================================
``trials.jsonl``            one line per trial, appended as they finish
``meta.json``               the settings the trials depend on (checked on resume)
``run.json``, ``card.json`` what a report needs besides the trials
``lessons.json``            the proposer's lessons
``preds/trial_<id>.npz``    each trial's out-of-fold predictions
``code/trial_<id>.py``      generated code of code trials
``evaluations.json``,       proposed evaluations and their code
``evaluations/<name>.py``
``analysis/``,              analyses, their results and the findings
``findings.json``
``logs/``                   output of generated code (never shown to an LLM)
``generated/``              one JSON record per piece of generated code, and
                            ``index.json`` listing them (:meth:`RunStore.log_code`)
``test.json``, ...          results of later steps (test, confirm, explain)
==========================  =================================================

Without a ``run_dir`` nothing is written, and results are only kept in memory.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import logging
import os
import tempfile
import threading
import time
from collections.abc import Iterator
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_RESERVED_CODE_KEYS = frozenset({"number", "kind", "file", "time", "code_sha"})


def _atomic_write_text(path: str, text: str) -> None:
    """Writes UTF-8 text atomically via a temporary file in the same dir."""
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=parent, prefix=".tmp_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        raise


@contextlib.contextmanager
def _file_lock(lock_path: str) -> Iterator[None]:
    """Cross-process advisory file lock (POSIX flock / Windows msvcrt)."""
    parent = os.path.dirname(os.path.abspath(lock_path))
    os.makedirs(parent, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as f:
        if os.name == "posix":
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        else:
            try:
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            except ImportError:
                yield


class RunStore:
    """Reads and writes one run's files.

    Args:
        run_dir: The run's directory, or ``None`` to keep nothing on disk.
        lessons_path: A JSON file of lessons shared across runs, keyed by
            search fingerprint.

    Examples:
        >>> store = RunStore(None)
        >>> store.save_result("test.json", {"auc": 0.8}, default=float)
        >>> store.read_json("test.json")
        {'auc': 0.8}
    """

    def __init__(self, run_dir: str | None, lessons_path: str | None = None):
        self.run_dir = run_dir or None
        self.lessons_path = lessons_path or None
        self._results: dict[str, Any] = {}
        self._code: list[dict[str, Any]] | None = None
        self._lock = threading.RLock()

    # ------------------------------------------------------------- paths
    def path(self, relative: str) -> str | None:
        """The absolute path of a run file, or ``None`` without a run_dir.

        Raises:
            ValueError: If ``relative`` escapes ``run_dir``.
        """
        if not self.run_dir:
            return None
        root = os.path.abspath(self.run_dir)
        if os.path.isabs(relative):
            raise ValueError(f"run file path must be relative, not {relative!r}")
        target = os.path.abspath(os.path.join(root, relative))
        if os.path.commonpath([root, target]) != root:
            raise ValueError(f"run file path {relative!r} escapes run_dir")
        return target

    def exists(self, relative: str) -> bool:
        path = self.path(relative)
        return path is not None and os.path.exists(path)

    def log_dir(self) -> str | None:
        """Where generated code's output goes."""
        return self.path("logs")

    def log_path(self, name: str) -> str | None:
        return self.path(os.path.join("logs", f"{name}.log"))

    # ------------------------------------------------------ text and JSON
    def write_text(self, relative: str, text: str) -> None:
        with self._lock:
            self._results.pop(relative, None)
            path = self.path(relative)
            if path is None:
                return
            _atomic_write_text(path, text)

    def read_text(self, relative: str) -> str | None:
        with self._lock:
            path = self.path(relative)
            if path is None or not os.path.exists(path):
                return None
            with open(path, encoding="utf-8") as f:
                return f.read()

    def write_json(self, relative: str, data: Any, default=None) -> None:
        self.write_text(relative, json.dumps(data, indent=1, default=default))

    def read_json(self, relative: str) -> Any:
        """A result kept in memory, else the file, else ``None``."""
        with self._lock:
            if relative in self._results:
                return copy.deepcopy(self._results[relative])
            text = self.read_text(relative)
            return None if text is None else json.loads(text)

    def remove(self, relative: str) -> None:
        """Forgets a result, in memory and on disk."""
        with self._lock:
            self._results.pop(relative, None)
            path = self.path(relative)
            if path is not None and os.path.exists(path):
                os.remove(path)

    def save_result(self, name: str, out: dict[str, Any], default) -> None:
        """Keeps a result in memory and, with a run_dir, writes it there.

        The in-memory copy is what flags and reports read, so they work
        without a run_dir; it is the same JSON as the file.
        """
        with self._lock:
            text = json.dumps(out, indent=1, default=default)
            parsed = json.loads(text)
            path = self.path(name)
            if path is not None:
                _atomic_write_text(path, text)
            self._results[name] = parsed

    # ------------------------------------------------------------ trials
    def append_trial(self, record: dict[str, Any]) -> None:
        with self._lock:
            path = self.path("trials.jsonl")
            if path is None:
                return
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, default=str) + "\n")
                f.flush()

    def read_trials(self) -> list[dict[str, Any]]:
        text = self.read_text("trials.jsonl")
        if not text:
            return []
        lines = [line for line in text.splitlines() if line.strip()]
        trials: list[dict[str, Any]] = []
        for idx, line in enumerate(lines):
            try:
                trials.append(json.loads(line))
            except json.JSONDecodeError:
                if idx == len(lines) - 1:
                    logger.warning(
                        "Skipping truncated trailing line in %s",
                        self.path("trials.jsonl"),
                    )
                    break
                raise
        return trials

    # -------------------------------------------------------- predictions
    def save_arrays(self, relative: str, **arrays: Any) -> None:
        with self._lock:
            path = self.path(relative)
            if path is None:
                return
            parent = os.path.dirname(path)
            os.makedirs(parent, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=parent, prefix=".tmp_", suffix=".npz")
            os.close(fd)
            try:
                np.savez_compressed(tmp, **arrays)
                os.replace(tmp, path)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.remove(tmp)
                raise

    def load_arrays(self, relative: str) -> dict[str, np.ndarray] | None:
        with self._lock:
            path = self.path(relative)
            if path is None or not os.path.exists(path):
                return None
            with np.load(path, allow_pickle=False) as data:
                return {k: data[k] for k in data.files}

    # ----------------------------------------------------------- settings
    def check_settings(self, settings: dict[str, Any]) -> None:
        """Records the run's settings in ``meta.json``, or checks them on resume.

        A changed search space alone is allowed: it only bounds new proposals.

        Raises:
            ValueError: If the run_dir holds a run with different settings.
        """
        with self._lock:
            stored = self.read_json("meta.json")
            if stored is not None:
                changed = [
                    k for k, v in settings.items() if k in stored and stored[k] != v
                ]
                if changed == ["space"]:
                    logger.warning(
                        "%s was started with a different search space; its trials "
                        "are kept and new proposals use the current space",
                        self.run_dir,
                    )
                    self.write_json("meta.json", settings)
                    return
                if changed:
                    raise ValueError(
                        f"{self.run_dir} holds a run with a different "
                        f"{', '.join(changed)}; resuming would mix its trials with "
                        "this run's. Use a new run_dir, or delete this one to start "
                        "over."
                    )
                return
            if self.exists("trials.jsonl"):
                logger.warning(
                    "%s has no meta.json, so its settings cannot be checked; the "
                    "current ones are recorded", self.run_dir,
                )
            self.write_json("meta.json", settings)

    # ------------------------------------------------------------ lessons
    def read_shared_lessons(self) -> dict[str, Any]:
        """Lessons per search fingerprint; an older plain list is set aside."""
        if not self.lessons_path or not os.path.exists(self.lessons_path):
            return {}
        with open(self.lessons_path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
        logger.warning(
            "%s holds lessons without a search fingerprint; they are not "
            "reused and will be replaced",
            self.lessons_path,
        )
        return {}

    def save_lessons(self, lessons: list[str], fingerprint: str, search: str) -> None:
        """Writes the run's lessons, and the shared lessons file if any."""
        with self._lock:
            self.write_json("lessons.json", lessons)
            if self.lessons_path:
                lock_path = f"{os.path.abspath(self.lessons_path)}.lock"
                with _file_lock(lock_path):
                    stored = self.read_shared_lessons()
                    stored[fingerprint] = {"search": search, "lessons": lessons}
                    _atomic_write_text(
                        self.lessons_path, json.dumps(stored, indent=1)
                    )

    # ---------------------------------------------------- generated code
    def _generated(self) -> list[dict[str, Any]]:
        if self._code is None:
            index = self.read_json("generated/index.json") or []
            self._code = [
                self.read_json(f"generated/{row['file']}") or dict(row)
                for row in index
            ]
        return self._code

    def generated(self) -> list[dict[str, Any]]:
        """Every logged piece of generated code, oldest first (resumed runs
        included)."""
        with self._lock:
            return copy.deepcopy(self._generated())

    def log_code(self, kind: str, code: str, **fields: Any) -> int:
        """Records one piece of generated code, whatever happened to it.

        Every attempt is kept, also those rejected before they ran (a failed
        static check, a repeat) or that failed while running, so a run's
        generated code can be read in one place: ``generated/NNNN_<kind>.json``
        per attempt, listed in ``generated/index.json``. Without a run_dir
        the records are kept in memory only.

        Args:
            kind: ``code`` (a model), ``evaluation`` or ``analysis``.
            code: The source.
            **fields: What is known so far: ``cycle``, ``agent``,
                ``strategy``, ``name``, ``rationale``, ``status``,
                ``reason``...

        Returns:
            The record's number, for :meth:`update_code`.

        Examples:
            >>> store = RunStore(None)
            >>> n = store.log_code("code", "def build_and_train(): ...",
            ...                    status="proposed")
            >>> store.update_code(n, status="scored", score=0.41)
            >>> store.generated()[0]["status"], store.generated()[0]["score"]
            ('scored', 0.41)
        """
        with self._lock:
            records = self._generated()
            number = len(records)
            clean_fields = {
                k: v for k, v in fields.items()
                if k not in _RESERVED_CODE_KEYS and k != "code"
            }
            record = {
                "number": number,
                "kind": kind,
                "file": f"{number:04d}_{kind}.json",
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "code_sha": hashlib.sha256(code.encode("utf-8")).hexdigest()[:12],
                **clean_fields,
                "code": code,
            }
            records.append(record)
            self._write_code(record)
            return number

    def update_code(self, number: int, **fields: Any) -> None:
        """Adds what happened next to a logged piece of code."""
        with self._lock:
            record = self._generated()[number]
            clean_fields = {
                k: v for k, v in fields.items()
                if k not in _RESERVED_CODE_KEYS and k != "code"
            }
            code = record.pop("code", None)
            record.update(clean_fields)
            if code is not None:
                record["code"] = code  # keep the source last, after the summary
            self._write_code(record)

    def _write_code(self, record: dict[str, Any]) -> None:
        if not self.run_dir:
            return
        self.write_json(f"generated/{record['file']}", record, default=str)
        summary = (
            "number", "kind", "cycle", "agent", "name", "status",
            "trial_id", "score", "file",
        )
        self.write_json(
            "generated/index.json",
            [{k: r.get(k) for k in summary} for r in self._generated()],
            default=str,
        )
