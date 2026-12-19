"""End-to-end protocol runner for unified-embedding mortality models on MIMIC-IV.

Trains and evaluates a unified-embedding model (MLP / RNN / Transformer /
BottleneckTransformer / EHRMamba / JambaEHR) on a MIMIC-IV mortality task,
then writes per-sample predictions to CSV and run metrics to JSON.

Tasks
-----
--task labs (default)
    LabsMIMIC4: 10-dim lab vectors only.

--task notes_labs (recommended for multimodal)
    NotesLabsMIMIC4: notes + 10-dim lab vectors.

(The CXR task classes land in a follow-up commit, which will add a
``notes_labs_cxr`` choice here.)

At the end of a run the runner prints and writes ``metrics.json`` with the
per-epoch train time, evaluation/inference time, and frozen-text cache
stats (hits, misses, size). That file is what the cache on/off A/B reads.

Example
-------
    python examples/mortality_prediction/unified_embedding_e2e_mimic4.py \\
      --ehr-root /path/to/mimiciv/2.2 \\
      --task labs \\
      --model transformer \\
      --heads 4 --num-layers 2 \\
      --dev --device cpu \\
      --epochs 1 --batch-size 32 --lr 1e-3 \\
      --output-dir ./output/unified_e2e

    # Notes + labs with the text cache disabled (cache A/B, off arm):
    python examples/mortality_prediction/unified_embedding_e2e_mimic4.py \\
      --ehr-root /data/mimic-iv/2.2 --note-root /data/mimic-iv/note \\
      --task notes_labs --model transformer \\
      --no-cache-frozen-text --max-frozen-text-cache 0
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import math
import os
import resource
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

try:
    import psutil
except ImportError:  # pragma: no cover - psutil ships with wandb
    psutil = None

from pyhealth.datasets import (
    MIMIC4Dataset,
    get_dataloader,
    split_by_patient,
    split_by_sample,
)
from pyhealth.models import (
    MLP,
    RNN,
    Transformer,
    UnifiedMultimodalEmbeddingModel,
)
from pyhealth.models.bottleneck_transformer import BottleneckTransformer
from pyhealth.models.ehrmamba import EHRMamba
from pyhealth.models.jamba_ehr import JambaEHR
from pyhealth.tasks.multimodal_mimic4 import LabsMIMIC4, NotesLabsMIMIC4
from pyhealth.trainer import Trainer, _cpu_seconds
from pyhealth.utils import set_seed, write_run_config

logger = logging.getLogger(__name__)


class WandbLogger:
    def __init__(
        self,
        enabled: bool,
        project: str,
        entity: Optional[str],
        run_name: str,
        tags: list[str],
        config: Dict[str, Any],
        group: Optional[str] = None,
        job_type: Optional[str] = None,
    ) -> None:
        self.enabled = enabled
        self.group = group
        self.job_type = job_type
        self._run = None
        if self.enabled:
            import wandb

            self._run = wandb.init(
                project=project,
                entity=entity,
                name=run_name,
                tags=tags,
                config=config,
                group=group,
                job_type=job_type,
            )

    def log(self, data: Dict[str, Any], step: Optional[int] = None) -> None:
        if self.enabled:
            self._run.log(data, step=step)

    def summary(self, data: Dict[str, Any]) -> None:
        """Set once-per-run values as run-table columns, not a history series.

        Example:
            >>> WandbLogger(False, "p", None, "r", [], {}).summary({"a": 1})
        """
        if self.enabled:
            self._run.summary.update(data)

    def log_memory_snapshot(self, path: Path, html_max_mb: float = 50.0) -> None:
        """Attach a CUDA memory snapshot to the run.

        The pickle is always uploaded as a ``memory-snapshot`` artifact (open
        it at https://pytorch.org/memory_viz). An interactive HTML timeline
        is also logged under ``vram/memory_timeline`` when the pickle is at
        most ``html_max_mb``: larger pages are too heavy for the W&B UI.
        The timeline uses the private ``torch.cuda._memory_viz`` module, so
        any failure here only warns; the run's results are already saved.
        """
        if not self.enabled:
            return
        import wandb

        path = Path(path)
        try:
            artifact = wandb.Artifact(
                f"vram-snapshot-{self._run.id}", type="memory-snapshot"
            )
            artifact.add_file(str(path))
            self._run.log_artifact(artifact)
        except Exception as exc:  # never fail a finished run over an upload
            logger.warning("Could not upload memory snapshot %s: %s", path, exc)
        size_mb = path.stat().st_size / 2**20
        if size_mb > html_max_mb:
            logger.warning(
                "Memory snapshot is %.0f MB (over %.0f MB): uploaded as an "
                "artifact only, no inline timeline. Lower "
                "--memory-snapshot-batches for an inline one.",
                size_mb,
                html_max_mb,
            )
            return
        try:
            import pickle

            from torch.cuda import _memory_viz

            with open(path, "rb") as handle:
                snapshot = pickle.load(handle)
            self._run.log(
                {"vram/memory_timeline": wandb.Html(_memory_viz.trace_plot(snapshot))}
            )
        except Exception as exc:
            logger.warning("Could not render memory timeline: %s", exc)

    def finish(self) -> None:
        if self.enabled:
            self._run.finish()


def _require_build_workers(
    args: argparse.Namespace, sample_dataset: Any = None
) -> None:
    """Refuse ``--num-workers < 1`` when the runner builds the dataset itself.

    A zero-worker distributed cluster never computes (no workers run the
    tasks), so the build hangs; the local-scheduler path avoids the hang
    but ``set_task`` then divides the patient list by the worker count.
    A negative count fails even earlier inside the Dask/torch loader
    construction, with an error that never names the flag. Either way
    fewer than one worker cannot build. Zero is still fine for loading
    a prebuilt ``sample_dataset`` (plain main-process torch loading).

    Example:
        >>> _require_build_workers(
        ...     argparse.Namespace(num_workers=1), sample_dataset=None)
        >>> _require_build_workers(
        ...     argparse.Namespace(num_workers=0), sample_dataset=object())
    """
    if sample_dataset is None and args.num_workers < 1:
        raise RuntimeError(
            f"--num-workers {args.num_workers} cannot build the dataset: "
            "the distributed Dask cluster would start with no workers and "
            "never compute, and the local-scheduler path "
            "(--no-dask-distributed) still divides by the worker count in "
            "set_task. Pass --num-workers 1 or more when the runner builds "
            "the dataset itself."
        )


def _build_base_dataset(args: argparse.Namespace) -> MIMIC4Dataset:
    ehr_tables = ["labevents"]
    note_tables = None

    if args.task == "notes_labs":
        if not args.note_root:
            raise ValueError("--task notes_labs requires --note-root.")
        note_tables = ["discharge", "radiology"]

    return MIMIC4Dataset(
        ehr_root=args.ehr_root,
        ehr_tables=ehr_tables,
        note_root=args.note_root if note_tables else None,
        note_tables=note_tables,
        cache_dir=args.cache_dir,
        dev=args.dev if args.dev else False,
        num_workers=args.num_workers,
        use_dask_distributed=args.use_dask_distributed,
    )


# Architecture flags each backbone actually consumes. Anything else the parser
# accepts is inert for that model and is warned about at startup, so a launcher
# can never appear to set something that never reached the model. --dropout is
# absent for mlp on purpose: pyhealth.models.mlp.MLP has no dropout parameter,
# and it takes **kwargs, so passing one is swallowed rather than rejected.
_ARCH_FLAGS_USED: Dict[str, Tuple[str, ...]] = {
    "mlp": ("embedding_dim", "hidden_dim"),
    "rnn": (
        "embedding_dim",
        "hidden_dim",
        "dropout",
        "rnn_type",
        "rnn_layers",
        "bidirectional",
    ),
    "transformer": ("embedding_dim", "dropout", "heads", "num_layers"),
    "bottleneck_transformer": (
        "embedding_dim",
        "dropout",
        "heads",
        "num_layers",
        "bottlenecks_n",
        "fusion_startidx",
    ),
    "ehrmamba": (
        "embedding_dim",
        "dropout",
        "num_layers",
        "mamba_state_size",
        "mamba_conv_kernel",
    ),
    "jambaehr": (
        "embedding_dim",
        "dropout",
        "heads",
        "mamba_state_size",
        "mamba_conv_kernel",
        "jamba_transformer_layers",
        "jamba_mamba_layers",
    ),
}

_ARCH_FLAGS_ALL: Tuple[str, ...] = tuple(
    sorted({flag for flags in _ARCH_FLAGS_USED.values() for flag in flags})
)


def _inert_arch_flags(model: str) -> List[str]:
    """Architecture flags this backbone ignores, as CLI spellings."""
    used = set(_ARCH_FLAGS_USED[model])
    return ["--" + f.replace("_", "-") for f in _ARCH_FLAGS_ALL if f not in used]


def _nondefault_inert_flags(args: argparse.Namespace) -> List[str]:
    """Inert flags the user set to a non-default value, as CLI spellings.

    Compared against a fresh defaults namespace from the same parser, so
    only an explicitly (or programmatically) changed value warns. The
    full inert list is still recorded in ``run_config.json``.
    """
    defaults = vars(parse_args(["--ehr-root", "probe"]))
    current = vars(args)
    set_flags = []
    for flag in _inert_arch_flags(args.model):
        dest = flag[2:].replace("-", "_")
        if current.get(dest) != defaults.get(dest):
            set_flags.append(flag)
    return set_flags


# Modality -> task input fields removed at the model stage. Siblings drop
# together: labs goes with its observation mask, notes with the single
# admission-note field that carries both text and note times.
_DROP_MODALITY_FIELDS = {
    "labs": ("labs", "labs_mask"),
    "notes": ("admission_note_times",),
}


def _check_drop_modality(args: argparse.Namespace) -> None:
    """Refuse a ``--drop-modality`` combination that drops nothing or all.

    Needs only ``task`` and ``drop_modality``, so the experiment driver
    uses it to refuse bad ablations before running anything. Raises
    ``ValueError``; the CLI turns it into a parse error.

    Example:
        >>> _check_drop_modality(
        ...     argparse.Namespace(task="notes_labs", drop_modality=["notes"]))
        >>> _check_drop_modality(
        ...     argparse.Namespace(task="labs", drop_modality=["labs"]))
        Traceback (most recent call last):
        ...
        ValueError: --drop-modality ['labs'] leaves no input modality: ...
    """
    drop = args.drop_modality or []
    if len(set(drop)) != len(drop):
        raise ValueError(f"--drop-modality contains duplicates: {drop}.")
    available = {
        "labs": {"labs", "labs_mask"},
        "notes_labs": {"admission_note_times", "labs", "labs_mask"},
    }[args.task]
    dropped = {f for m in drop for f in _DROP_MODALITY_FIELDS[m]}
    if dropped - available:
        raise ValueError(
            f"--drop-modality {drop} has no fields to remove for --task "
            f"{args.task}: it only has {sorted(available)}."
        )
    if not (set(available) - dropped) & {"labs", "admission_note_times"}:
        raise ValueError(
            f"--drop-modality {drop} leaves no input modality: dropping "
            "everything is refused."
        )


def _build_task(args: argparse.Namespace):
    if args.task == "notes_labs":
        task = NotesLabsMIMIC4(
            window_hours=args.observation_window_hours,
        )
    elif args.task == "labs":
        task = LabsMIMIC4(window_hours=args.observation_window_hours)
    else:
        raise ValueError(f"Unknown task: {args.task}")
    drop = getattr(args, "drop_modality", None) or []
    if drop:
        dropped = {f for m in drop for f in _DROP_MODALITY_FIELDS[m]}
        task.input_schema = {
            key: value
            for key, value in task.input_schema.items()
            if key not in dropped
        }
    return task


def _is_mortality_task(task: str) -> bool:
    """Whether this --task value predicts in-hospital mortality.

    Derived from each task class's ``output_schema`` (both declare
    ``{"mortality": "binary"}``), not from the task name alone, so a
    future non-mortality task stays silent.
    """
    task_classes = {"labs": LabsMIMIC4, "notes_labs": NotesLabsMIMIC4}
    task_cls = task_classes.get(task)
    return task_cls is not None and "mortality" in task_cls.output_schema


def _split_dataset(
    dataset: Any, seed: int, allow_leaky_split: bool = False
) -> Tuple[Any, Any, Any, str]:
    """Split by patient. Refuse the leaky by-sample fallback unless asked.

    The fallback puts a patient with several admissions in both train and
    test, which inflates every metric. A run that cannot be split correctly
    stops rather than quietly producing numbers nobody can use. The mode is
    returned and recorded alongside the run's results.
    """
    train_ds, val_ds, test_ds = split_by_patient(dataset, [0.8, 0.1, 0.1], seed=seed)
    if len(train_ds) > 0 and len(test_ds) > 0:
        return train_ds, val_ds, test_ds, "by_patient"

    if not allow_leaky_split:
        raise RuntimeError(
            f"split_by_patient produced an empty split (train={len(train_ds)}, "
            f"test={len(test_ds)}) on {len(dataset)} samples. The by-sample "
            "fallback would put the same patient in train and test, so this "
            "run is refused. Widen the cohort, or pass --allow-leaky-split if "
            "you are running a smoke test and know the metrics are garbage."
        )

    warnings.warn(
        "Falling back to split_by_sample at your request. The same patient "
        "may now appear in train and test, so these metrics are optimistic "
        "and not comparable to patient-split runs.",
        RuntimeWarning,
        stacklevel=2,
    )
    train_ds, val_ds, test_ds = split_by_sample(dataset, [0.8, 0.1, 0.1], seed=seed)
    return train_ds, val_ds, test_ds, "by_sample_fallback_leaky"


def _window_suffix(observation_window_hours: float) -> str:
    """Directory/name suffix for the observation-window arm.

    An observation-window arm is a different experiment from the full-stay
    run at the same task/model/seed; without the suffix the two share an
    output directory and a W&B run name.
    """
    return f"_w{observation_window_hours:g}" if observation_window_hours else ""


def _optimizer_settings(args: argparse.Namespace):
    """Resolve optimizer settings from the CLI only.

    There used to be a per-model branch here that gave
    bottleneck_transformer max_grad_norm=0.5 and Adam eps=1e-6 while every
    other backbone got 1.0 and 1e-8, so a six-backbone table that read as
    compute-matched was not. If a model needs different optimizer settings,
    the launcher has to say so.
    """
    return args.lr, args.max_grad_norm, {"lr": args.lr, "eps": args.adam_eps}


def _select_inference_loader(test_loader, val_loader, train_loader):
    """Name the split predictions come from, warning when it is not test.

    The old ``test_loader or val_loader or train_loader`` chain could report
    training metrics as test with nothing saying so. The split is now named,
    warned about, and recorded.
    """
    if test_loader is not None:
        return test_loader, "test"
    if val_loader is not None:
        warnings.warn(
            "No test split available; reporting predictions from the VALIDATION "
            "split. These are not test metrics.",
            RuntimeWarning,
            stacklevel=2,
        )
        return val_loader, "val"
    warnings.warn(
        "No test or validation split available; reporting predictions from "
        "the TRAINING split. These metrics are held-in and meaningless as a "
        "generalisation estimate.",
        RuntimeWarning,
        stacklevel=2,
    )
    return train_loader, "train"


def _peak_rss_mb() -> float:
    """Peak resident set size of this process so far, in MiB.

    ``ru_maxrss`` is in bytes on macOS and in KiB on Linux.

    Example:
        >>> isinstance(_peak_rss_mb(), float)
        True
    """
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / 2**20 if sys.platform == "darwin" else peak / 2**10, 1)


class _PeakPss:
    """Sample the process tree's PSS every ``interval_s`` and keep the peak.

    PSS needs ``memory_full_info().pss`` from psutil, which Linux has and
    macOS does not; there ``peak_mb`` stays ``None``. Children are summed
    so dataloader workers count, with shared pages split between them.
    """

    def __init__(self, interval_s: float = 0.2) -> None:
        self.interval_s = interval_s
        self.peak_mb = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()

    def _sample(self) -> None:
        if psutil is None:
            return
        try:
            proc = psutil.Process()
            while True:
                total = 0
                for p in [proc, *proc.children(recursive=True)]:
                    try:
                        total += p.memory_full_info().pss
                    except psutil.NoSuchProcess:
                        continue
                mb = round(total / 2**20, 1)
                if self.peak_mb is None or mb > self.peak_mb:
                    self.peak_mb = mb
                if self._stop.wait(self.interval_s):
                    return
        except (AttributeError, psutil.Error):
            return


def _positive_rate(samples: Any, label_key: str) -> Optional[float]:
    """Fraction of positive labels over every sample, to 4 decimals.

    The runner counts the whole cohort before the train/val/test split, so
    this is the cohort rate, not a split rate.

    Example:
        >>> _positive_rate([{"y": 1}, {"y": 0}, {"y": 0}, {"y": 0}], "y")
        0.25
    """
    total = len(samples)
    if total == 0:
        return None
    positives = sum(float(samples[i][label_key]) for i in range(total))
    return round(positives / total, 4)


def _build_unified_embedding(
    args: argparse.Namespace, sample_dataset: Any
) -> UnifiedMultimodalEmbeddingModel:
    return UnifiedMultimodalEmbeddingModel(
        processors=sample_dataset.input_processors,
        embedding_dim=args.embedding_dim,
        freeze_text_encoder=args.freeze_encoder,
        cache_frozen_text=args.cache_frozen_text,
        max_frozen_text_cache=args.max_frozen_text_cache,
    )


def _build_model(args: argparse.Namespace, sample_dataset: Any, unified):
    set_inert = _nondefault_inert_flags(args)
    if set_inert:
        logger.warning(
            "%s ignores these flags: %s. Do not read them as settings that "
            "took effect.",
            args.model,
            " ".join(set_inert),
        )

    if args.model == "mlp":
        return MLP(
            dataset=sample_dataset,
            embedding_dim=args.embedding_dim,
            hidden_dim=args.hidden_dim,
            unified_embedding=unified,
        )
    if args.model == "rnn":
        return RNN(
            dataset=sample_dataset,
            embedding_dim=args.embedding_dim,
            hidden_dim=args.hidden_dim,
            unified_embedding=unified,
            rnn_type=args.rnn_type,
            num_layers=args.rnn_layers,
            dropout=args.dropout,
            bidirectional=args.bidirectional,
        )
    if args.model == "transformer":
        return Transformer(
            dataset=sample_dataset,
            embedding_dim=args.embedding_dim,
            heads=args.heads,
            num_layers=args.num_layers,
            dropout=args.dropout,
            unified_embedding=unified,
        )
    if args.model == "bottleneck_transformer":
        return BottleneckTransformer(
            dataset=sample_dataset,
            embedding_dim=args.embedding_dim,
            bottlenecks_n=args.bottlenecks_n,
            fusion_startidx=args.fusion_startidx,
            num_layers=args.num_layers,
            heads=args.heads,
            dropout=args.dropout,
            unified_embedding=unified,
        )
    if args.model == "ehrmamba":
        return EHRMamba(
            dataset=sample_dataset,
            embedding_dim=args.embedding_dim,
            num_layers=args.num_layers,
            state_size=args.mamba_state_size,
            conv_kernel=args.mamba_conv_kernel,
            dropout=args.dropout,
            unified_embedding=unified,
        )
    if args.model == "jambaehr":
        return JambaEHR(
            dataset=sample_dataset,
            embedding_dim=args.embedding_dim,
            num_transformer_layers=args.jamba_transformer_layers,
            num_mamba_layers=args.jamba_mamba_layers,
            heads=args.heads,
            dropout=args.dropout,
            state_size=args.mamba_state_size,
            conv_kernel=args.mamba_conv_kernel,
            unified_embedding=unified,
        )
    raise ValueError(f"Unknown model: {args.model}")


def _write_predictions(
    output_csv: Path,
    patient_ids: list[str],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    eval_split: str,
) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    y_true_flat = y_true.reshape(-1).tolist()
    y_prob_flat = y_prob.reshape(-1).tolist()

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "patient_id",
                "y_true",
                "y_prob",
                "y_pred_threshold_0_5",
                "eval_split",
            ],
        )
        writer.writeheader()
        for idx, prob in enumerate(y_prob_flat):
            writer.writerow(
                {
                    "patient_id": patient_ids[idx],
                    "y_true": int(y_true_flat[idx]),
                    "y_prob": float(prob),
                    "y_pred_threshold_0_5": int(float(prob) >= 0.5),
                    "eval_split": eval_split,
                }
            )


class _EpochTimedLoader:
    """Wrap a training loader to record per-epoch wall and CPU time.

    ``Trainer.train`` returns ``None`` and its epoch loop lives inside the
    Trainer, so the runner cannot time epochs without changing the Trainer.
    The training loop calls ``iter(loader)`` once per epoch (initially, then
    again each time the iterator is exhausted), so each ``__iter__`` call
    marks an epoch boundary. Everything else delegates to the wrapped
    loader, so shuffling and seeding behavior is unchanged.

    Each hook in ``batch_hooks`` is called with the running batch count
    (1-based, across epochs) and the batch, just before the batch is handed
    to the Trainer. Being called with ``n`` therefore means ``n - 1``
    training steps have completed.
    """

    def __init__(self, loader: Any) -> None:
        self._loader = loader
        self.epoch_boundaries: List[float] = []
        self.cpu_boundaries: List[Any] = []
        self.batch_hooks: List[Callable[[int, Any], None]] = []
        self.batches_fetched = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._loader, name)

    def __len__(self) -> int:
        return len(self._loader)

    def __iter__(self):
        self.epoch_boundaries.append(time.perf_counter())
        self.cpu_boundaries.append(_cpu_seconds())
        if not self.batch_hooks:
            return iter(self._loader)
        return self._counted(iter(self._loader))

    def _counted(self, batches):
        for batch in batches:
            self.batches_fetched += 1
            for hook in self.batch_hooks:
                hook(self.batches_fetched, batch)
            yield batch

    def epoch_seconds(self) -> List[float]:
        """Per-epoch durations; the last epoch ends when training returns."""
        ends = self.epoch_boundaries[1:] + [time.perf_counter()]
        return [end - start for start, end in zip(self.epoch_boundaries, ends)]

    def epoch_cpu_seconds(self) -> List[Any]:
        """Per-epoch CPU seconds; ``None`` where the clock is unavailable."""
        ends = self.cpu_boundaries[1:] + [_cpu_seconds()]
        return [
            None
            if start is None or end is None
            else max(end - start, 0.0)
            for start, end in zip(self.cpu_boundaries, ends)
        ]


def _reset_cuda_peak_stats(device=None) -> None:
    """Reset CUDA peak counters so this run owns its VRAM peaks.

    The experiment driver runs several arms in one process, so the peaks
    must be reset at the start of each run: without this, the second arm
    would inherit the first arm's maxima.

    Args:
        device: The run's ``--device`` flag. The peaks are reset on
            that device; ``None`` (or a non-CUDA flag) keeps the
            current device.
    """
    if torch.cuda.is_available():
        if device is None or str(device).split(":")[0] == "cuda":
            cuda_device = device
        else:
            cuda_device = None
        torch.cuda.reset_peak_memory_stats(cuda_device)


def _collect_hardware(device: Optional[str]) -> Dict[str, Any]:
    """Record GPU identity, thread pinning, and peak VRAM for this run.

    Args:
        device: The runner's ``--device`` flag. ``None`` means the
            Trainer picks cuda when available, cpu otherwise.

    Returns:
        A ``hardware`` mapping for ``metrics.json``: ``gpu_model`` (the
        device name from torch, or ``"cpu"``), ``gpu_count`` (1 on GPU, 0
        on CPU — the run uses one device, not every visible one),
        ``thread_pinning`` (the ``OMP_NUM_THREADS`` value, or
        ``"unset"``), and the CUDA allocated/reserved peaks in MB (null
        on CPU). Peaks come from ``torch.cuda`` counters, never
        nvidia-smi.

    Example:
        >>> hw = _collect_hardware("cpu")
        >>> (hw["gpu_model"], hw["gpu_count"], hw["vram_allocated_peak_mb"])
        ('cpu', 0, None)
    """
    thread_pinning = os.environ.get("OMP_NUM_THREADS", "unset")
    use_cuda = torch.cuda.is_available() and (
        device is None or str(device).split(":")[0] == "cuda"
    )
    if not use_cuda:
        return {
            "gpu_model": "cpu",
            "gpu_count": 0,
            "thread_pinning": thread_pinning,
            "vram_allocated_peak_mb": None,
            "vram_reserved_peak_mb": None,
        }
    return {
        "gpu_model": torch.cuda.get_device_name(device),
        "gpu_count": 1,
        "thread_pinning": thread_pinning,
        "vram_allocated_peak_mb": round(
            torch.cuda.max_memory_allocated(device) / 2**20, 2
        ),
        "vram_reserved_peak_mb": round(
            torch.cuda.max_memory_reserved(device) / 2**20, 2
        ),
    }


class _MemorySnapshot:
    """Record every CUDA allocation for the first N training batches.

    Uses PyTorch's allocator history: each allocation and free is kept with
    its size and Python stack, and :meth:`dump` writes them to a pickle that
    https://pytorch.org/memory_viz renders as a timeline. Recording starts
    before the Trainer moves the model to the device, so weights, gradients,
    optimizer state, and activations all carry stack traces. It stops once
    ``batches`` training steps have run (see :meth:`on_batch`), or when
    training ends sooner.

    Recording is best effort: on CPU, or if the allocator API is missing or
    fails, it only warns and the run continues unrecorded.

    Args:
        path: Where to write the pickle.
        batches: Training batches to record.
        max_entries: Allocator events kept. When a recording has more, the
            oldest events are dropped first.

    Example:
        >>> snap = _MemorySnapshot(Path("vram.pickle"), batches=2)
        >>> snap.start("cpu")  # warns: no CUDA device
        >>> (snap.active, snap.saved)
        (False, None)
    """

    def __init__(self, path: Path, batches: int, max_entries: int = 200_000) -> None:
        self.path = Path(path)
        self.batches = batches
        self.max_entries = max_entries
        self.active = False
        self.saved: Optional[Path] = None

    def start(self, device: Optional[str]) -> None:
        if not (
            torch.cuda.is_available()
            and (device is None or str(device).split(":")[0] == "cuda")
        ):
            logger.warning(
                "--memory-snapshot records CUDA allocations, but this run "
                "is not on a CUDA device. No snapshot will be written."
            )
            return
        try:
            torch.cuda.memory._record_memory_history(
                max_entries=self.max_entries, stacks="python"
            )
        except Exception as exc:
            logger.warning("Could not start CUDA memory recording: %s", exc)
            return
        self.active = True

    def on_batch(self, n_fetched: int, batch: Any = None) -> None:
        """Dump once batch ``batches + 1`` is fetched: ``batches`` steps ran."""
        if self.active and n_fetched > self.batches:
            self.dump()

    def dump(self) -> None:
        """Write the pickle and stop recording. Does nothing if not recording."""
        if not self.active:
            return
        self.active = False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            torch.cuda.memory._dump_snapshot(str(self.path))
            self.saved = self.path
            logger.info("Saved CUDA memory snapshot to %s", self.path)
        except Exception as exc:
            logger.warning("Could not write memory snapshot: %s", exc)
        finally:
            try:
                torch.cuda.memory._record_memory_history(enabled=None)
            except Exception:
                pass


def _batch_size(batch: Any) -> Optional[int]:
    """Samples in a collated batch: the length of its first sized field.

    Example:
        >>> _batch_size({"patient_id": ["a", "b", "c"], "label": None})
        3
        >>> _batch_size(None) is None
        True
    """
    if isinstance(batch, dict):
        for value in batch.values():
            try:
                return len(value)
            except TypeError:
                continue
    return None


class _StepFlops:
    """Count the FLOPs of the first training step.

    Uses ``torch.utils.flop_counter.FlopCounterMode`` from just before
    batch 1 reaches the Trainer until batch 2 is fetched, so the count
    covers that step's forward, backward, and optimizer update (the
    optimizer adds next to nothing: its elementwise ops are not counted).
    Only one step is counted because the counter slows every op it sees,
    and counting it never touches RNG or the data order.

    What is counted: matmuls, linear layers, convolutions, and attention
    (including SDPA). Not counted: elementwise ops and anything without a
    FLOP formula, notably cuDNN RNN kernels, so ``--model rnn`` on CUDA
    reads low; on CPU its GRU/LSTM decomposes into counted matmuls. The
    first step also sees an empty frozen-text cache, so with
    ``--freeze-encoder`` it includes the full text-encoder forward that
    later epochs skip on cache hits.

    Counting is best effort: if the counter is missing or fails, it warns
    and the values stay ``None``.

    Example:
        >>> flops = _StepFlops()
        >>> flops.stop()  # nothing started: a no-op
        >>> flops.summary()["train_step_flops"] is None
        True
    """

    def __init__(self) -> None:
        self._mode: Any = None
        self.step_flops: Optional[int] = None
        self.batch_size: Optional[int] = None

    def on_batch(self, n_fetched: int, batch: Any = None) -> None:
        if n_fetched == 1:
            self._start(batch)
        else:
            self.stop()

    def _start(self, batch: Any) -> None:
        try:
            from torch.utils.flop_counter import FlopCounterMode

            mode = FlopCounterMode(display=False)
            mode.__enter__()
        except Exception as exc:
            logger.warning("Could not start the FLOP counter: %s", exc)
            return
        self._mode = mode
        self.batch_size = _batch_size(batch)

    def stop(self) -> None:
        """Stop counting and keep the total. Does nothing if not counting."""
        if self._mode is None:
            return
        mode, self._mode = self._mode, None
        try:
            mode.__exit__(None, None, None)
            self.step_flops = int(mode.get_total_flops())
        except Exception as exc:
            logger.warning("Could not read the FLOP counter: %s", exc)

    def summary(self) -> Dict[str, Any]:
        """The ``compute`` mapping for ``metrics.json`` and W&B."""
        per_sample = (
            round(self.step_flops / self.batch_size)
            if self.step_flops is not None and self.batch_size
            else None
        )
        return {
            "train_step_flops": self.step_flops,
            "train_step_batch_size": self.batch_size,
            "train_flops_per_sample": per_sample,
        }


def run(args: argparse.Namespace, sample_dataset: Any = None) -> Path:
    """Run the end-to-end protocol and write predictions + metrics.

    Args:
        args: Parsed CLI flags (see :func:`parse_args`).
        sample_dataset: Optional prebuilt sample dataset (e.g. synthetic in
            tests). When ``None`` (the CLI path), the MIMIC-IV dataset is
            loaded from ``args`` roots and the task is applied to it.
    """
    # A window of 0 keeps the full stay through discharge, so mortality
    # features can include data up to discharge or death and the label can
    # leak into the inputs. Warning only: driver arms share this path, so
    # they warn here too.
    if args.observation_window_hours == 0 and _is_mortality_task(args.task):
        logger.warning(
            "Task '%s' predicts in-hospital mortality with an observation "
            "window of 0: features cover the full stay through discharge, "
            "so the label can leak into the inputs. Pass "
            "--observation-window-hours to cap collection per admission.",
            args.task,
        )
    set_seed(args.seed)
    _require_build_workers(args, sample_dataset)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _reset_cuda_peak_stats(args.device)
    # Record "no drop" as an empty list (not null) so collected rows can
    # compare on it; the driver full arm already means it this way.
    args.drop_modality = args.drop_modality or []

    if sample_dataset is None:
        base_dataset = _build_base_dataset(args)
        task = _build_task(args)
        sample_dataset = base_dataset.set_task(task, num_workers=args.num_workers)
        if len(sample_dataset) == 0:
            raise RuntimeError(
                "Task produced zero samples. Check roots/tables or adjust settings."
            )

    train_ds, val_ds, test_ds, split_mode = _split_dataset(
        sample_dataset, seed=args.seed, allow_leaky_split=args.allow_leaky_split
    )

    unified = _build_unified_embedding(args, sample_dataset)
    model = _build_model(args, sample_dataset, unified)

    loader_kwargs: Dict[str, Any] = {
        "num_workers": args.num_workers,
        "pin_memory": args.pin_memory,
        "persistent_workers": args.persistent_workers,
        "prefetch_factor": (args.prefetch_factor if args.num_workers > 0 else None),
    }
    # get_dataloader refuses persistent workers on a shuffled loader: they
    # keep the first epoch's dataset copy, so reshuffling would not reach
    # them. Only the unshuffled validation and test loaders keep theirs.
    train_loader_kwargs = {**loader_kwargs, "persistent_workers": False}
    timed_train_loader = _EpochTimedLoader(
        get_dataloader(
            train_ds, batch_size=args.batch_size, shuffle=True, **train_loader_kwargs
        )
    )
    val_loader = (
        get_dataloader(
            val_ds, batch_size=args.batch_size, shuffle=False, **loader_kwargs
        )
        if len(val_ds) > 0
        else None
    )
    test_loader = (
        get_dataloader(
            test_ds, batch_size=args.batch_size, shuffle=False, **loader_kwargs
        )
        if len(test_ds) > 0
        else None
    )

    # Name the split predictions come from up front: it is recorded in
    # run_config.json alongside split_mode and the split sizes.
    inference_loader, eval_split = _select_inference_loader(
        test_loader, val_loader, timed_train_loader
    )

    # The task MUST be in the name. Without it, two arms of the same comparison
    # at the same seed, for example --task labs and --task notes_labs, resolve
    # to one directory and the second run overwrites the first. Same for a
    # --dev smoke check and an observation-window arm: without their
    # suffixes they would collide with the full run.
    dev_suffix = f"_dev{args.dev}" if args.dev else ""
    window_suffix = _window_suffix(args.observation_window_hours)
    drop = getattr(args, "drop_modality", None) or []
    drop_suffix = "".join(f"_no{m}" for m in sorted(drop))
    # The flag marks the config, not the outcome: a run that splits
    # cleanly by patient keeps the suffix, so the opt-in stays visible
    # in the directory name.
    leaky_suffix = "_allow_leaky" if args.allow_leaky_split else ""
    exp_name = (
        f"{args.task}_{args.model}_seed{args.seed}"
        f"{dev_suffix}{window_suffix}{drop_suffix}{leaky_suffix}"
    )
    output_dir = Path(args.output_dir)

    wandb_logger = WandbLogger(
        enabled=args.wandb,
        project=args.wandb_project,
        entity=args.wandb_entity,
        run_name=args.wandb_run_name or exp_name,
        tags=args.wandb_tags.split(",") if args.wandb_tags else [args.task, args.model],
        config=vars(args),
        # Group by arm and split by backbone so a many-cell sweep is
        # navigable instead of one flat list of runs.
        group=f"{args.task}{window_suffix}",
        job_type=args.model,
    )

    # Start before the Trainer exists: it moves the model to the device,
    # and allocations made before recording starts have no stack trace.
    snapshot: Optional[_MemorySnapshot] = None
    if getattr(args, "memory_snapshot", False):
        snapshot = _MemorySnapshot(
            output_dir / exp_name / "vram_snapshot.pickle",
            batches=args.memory_snapshot_batches,
        )
        snapshot.start(args.device)
        timed_train_loader.batch_hooks.append(snapshot.on_batch)
    step_flops = _StepFlops()
    timed_train_loader.batch_hooks.append(step_flops.on_batch)
    if args.model == "rnn" and (
        torch.cuda.is_available()
        and (args.device is None or str(args.device).split(":")[0] == "cuda")
    ):
        logger.warning(
            "FLOP counts miss cuDNN RNN kernels: train_step_flops for "
            "--model rnn on CUDA covers only the non-recurrent layers."
        )

    trainer = Trainer(
        model=model,
        metrics=["pr_auc", "roc_auc", "f1", "accuracy"],
        device=args.device,
        enable_logging=True,
        output_path=str(output_dir),
        exp_name=exp_name,
    )

    effective_lr, effective_max_grad_norm, optimizer_params = _optimizer_settings(
        args
    )

    write_run_config(
        str(output_dir / exp_name),
        {
            **vars(args),
            "split_mode": split_mode,
            "eval_split": eval_split,
            "inert_flags": _inert_arch_flags(args.model),
            "n_train": len(train_ds),
            "n_val": len(val_ds),
            "n_test": len(test_ds),
        },
    )

    epoch_train_seconds: List[float] = []
    epoch_train_cpu_seconds: List[Any] = []
    val_pr_auc_best = None
    pss = _PeakPss()
    pss.start()
    if args.epochs > 0 and len(train_ds) > 0:
        try:
            trainer.train(
                train_dataloader=timed_train_loader,
                val_dataloader=val_loader,
                epochs=args.epochs,
                optimizer_params=optimizer_params,
                weight_decay=args.weight_decay,
                max_grad_norm=effective_max_grad_norm,
                monitor="pr_auc",
                load_best_model_at_last=True,
                patience=args.patience,
                accumulation_steps=args.accumulation_steps,
                use_amp=args.use_amp,
                amp_dtype=args.amp_dtype,
            )
        finally:
            # A one-batch run never fetches batch 2; and a counter left
            # active would slow every later arm in the same process.
            step_flops.stop()
        epoch_train_seconds = timed_train_loader.epoch_seconds()
        epoch_train_cpu_seconds = timed_train_loader.epoch_cpu_seconds()
        if math.isfinite(trainer.best_score):
            val_pr_auc_best = trainer.best_score
    # Training ran out before the batch budget did (or never ran): save what
    # was recorded rather than nothing.
    if snapshot is not None:
        snapshot.dump()
    timed_train_loader.batch_hooks.clear()

    train_cpu_seconds = (
        round(sum(v for v in epoch_train_cpu_seconds if v is not None), 2)
        if any(v is not None for v in epoch_train_cpu_seconds)
        else None
    )
    train_cpu_util_pct = (
        round(100.0 * train_cpu_seconds / max(sum(epoch_train_seconds), 1e-9), 1)
        if train_cpu_seconds is not None and epoch_train_seconds
        else None
    )

    eval_seconds = 0.0
    test_scores: Dict[str, float] = {}
    if test_loader is not None:
        eval_start = time.perf_counter()
        test_scores = trainer.evaluate(test_loader)
        eval_seconds = time.perf_counter() - eval_start
        wandb_logger.log({f"test_{k}": v for k, v in test_scores.items()})

    inference_start = time.perf_counter()
    y_true, y_prob, _, patient_ids = trainer.inference(
        inference_loader, return_patient_ids=True
    )
    inference_seconds = time.perf_counter() - inference_start
    pss.stop()

    # metrics.json carries validation only, so without this the test numbers
    # worth reporting live nowhere on disk: only in stdout and W&B, and
    # recoverable afterwards only by re-scoring predictions by hand.
    if test_scores:
        test_path = output_dir / exp_name / "test_metrics.json"
        with open(test_path, "w") as handle:
            json.dump({"eval_split": eval_split, **test_scores}, handle, indent=2)

    output_csv = output_dir / exp_name / f"predictions_{args.model}.csv"
    _write_predictions(output_csv, patient_ids, y_true, y_prob, eval_split)

    note_processor = sample_dataset.input_processors.get("admission_note_times")
    label_key = next(iter(sample_dataset.output_processors))
    metrics = {
        "config": vars(args),
        "hardware": {
            **_collect_hardware(args.device),
            "peak_rss_mb": _peak_rss_mb(),
            "peak_pss_mb": pss.peak_mb,
        },
        "compute": step_flops.summary(),
        "note_length": getattr(note_processor, "max_length", None),
        "text_encoder": getattr(note_processor, "tokenizer_model", None),
        "positive_rate": _positive_rate(sample_dataset, label_key),
        "val_pr_auc_best": val_pr_auc_best,
        "split": {
            "train": len(train_ds),
            "val": len(val_ds),
            "test": len(test_ds) if test_ds is not None else 0,
        },
        "epoch_train_seconds": epoch_train_seconds,
        "epoch_train_cpu_seconds": epoch_train_cpu_seconds,
        "train_cpu_seconds": train_cpu_seconds,
        "train_cpu_util_pct": train_cpu_util_pct,
        "eval_seconds": eval_seconds,
        "inference_seconds": inference_seconds,
        "frozen_text_cache": unified.frozen_text_cache_stats,
        "test_scores": test_scores,
    }
    metrics_path = output_dir / exp_name / "metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True, default=str))

    print(f"Saved predictions to: {output_csv}")
    print(f"Saved metrics to: {metrics_path}")
    print(
        "epoch_train_seconds="
        f"{[round(t, 3) for t in epoch_train_seconds]} "
        f"train_cpu_seconds={train_cpu_seconds} "
        f"train_cpu_util_pct={train_cpu_util_pct} "
        f"eval_seconds={eval_seconds:.3f} "
        f"inference_seconds={inference_seconds:.3f} "
        f"frozen_text_cache={metrics['frozen_text_cache']} "
        f"train_step_flops={metrics['compute']['train_step_flops']}"
    )

    # Hardware peaks and FLOPs go to the W&B run summary too, so runs can be
    # sorted and filtered by them in the runs table, not only in metrics.json.
    wandb_logger.summary(
        {
            **{f"hardware/{k}": v for k, v in metrics["hardware"].items()},
            **{f"compute/{k}": v for k, v in metrics["compute"].items()},
        }
    )
    if snapshot is not None and snapshot.saved is not None:
        print(f"Saved CUDA memory snapshot to: {snapshot.saved}")
        wandb_logger.log_memory_snapshot(snapshot.saved)
    wandb_logger.finish()

    return output_csv


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run E2E unified embedding on MIMIC-IV mortality tasks."
    )
    parser.add_argument("--ehr-root", type=str, required=True)
    parser.add_argument("--note-root", type=str, default=None)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="./output/unified_e2e")

    parser.add_argument(
        "--task",
        type=str,
        choices=["labs", "notes_labs"],
        default="labs",
        help=(
            "notes_labs: admission-context text + labs (needs --note-root). "
            "labs: 10-dim lab vectors only."
        ),
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=[
            "mlp",
            "rnn",
            "transformer",
            "bottleneck_transformer",
            "ehrmamba",
            "jambaehr",
        ],
        default="rnn",
    )

    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate, same for every model.",
    )
    parser.add_argument(
        "--adam-eps",
        type=float,
        default=1e-8,
        help="Adam epsilon, same for every model (torch default).",
    )
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--use-amp",
        action="store_true",
        help="Enable automatic mixed precision training to reduce GPU memory usage.",
    )
    parser.add_argument(
        "--amp-dtype",
        type=str,
        default=None,
        choices=["bf16", "fp16"],
        help=(
            "AMP dtype. Requires --use-amp; passing this alone is an error "
            "rather than a silently fp32 run. Defaults to bf16 with --use-amp."
        ),
    )
    parser.add_argument(
        "--memory-snapshot",
        action="store_true",
        help=(
            "Record every CUDA allocation (size and Python stack) for the "
            "first --memory-snapshot-batches training batches and save it "
            "to vram_snapshot.pickle in the run directory. Open it at "
            "https://pytorch.org/memory_viz. With --wandb it is also "
            "uploaded as an artifact. CUDA only."
        ),
    )
    parser.add_argument(
        "--memory-snapshot-batches",
        type=int,
        default=20,
        help=(
            "Training batches the memory snapshot covers (default 20). The "
            "peak usually appears within the first few steps; more batches "
            "make a larger pickle."
        ),
    )
    parser.add_argument(
        "--accumulation-steps",
        type=int,
        default=1,
        help="Gradient accumulation steps (default 1, no accumulation).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help=(
            "Dask build workers and loader workers. Below 1 is refused "
            "when the runner builds the dataset itself (a zero-worker "
            "build hangs or divides by zero; a negative count dies "
            "inside loader construction); a prebuilt sample dataset may "
            "still load with 0."
        ),
    )
    parser.add_argument(
        "--no-dask-distributed",
        dest="use_dask_distributed",
        action="store_false",
        default=True,
        help=(
            "Skip the Dask distributed cluster for event caching and use "
            "the local scheduler instead."
        ),
    )
    parser.add_argument(
        "--pin-memory",
        action="store_true",
        help="Copy CPU tensors into page-locked memory in the loaders.",
    )
    parser.add_argument(
        "--persistent-workers",
        action="store_true",
        help=(
            "Keep validation and test loader workers alive between epochs "
            "(needs --num-workers > 0). The shuffled training loader always "
            "restarts its workers."
        ),
    )
    parser.add_argument(
        "--prefetch-factor",
        type=int,
        default=None,
        help="Batches each loader worker prefetches (needs --num-workers > 0).",
    )
    parser.add_argument(
        "--allow-leaky-split",
        action="store_true",
        default=False,
        help=(
            "Permit the by-sample split fallback when the patient split is "
            "empty. The same patient can then land in train and test. Smoke "
            "tests only -- the metrics are not usable."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument(
        "--dev",
        nargs="?",
        type=int,
        const=1000,
        default=0,
        help=(
            "Dev mode: cap the cohort at 1000 patients for fast iteration "
            "(bare --dev means 1000). Only 0 (off, full dataset) and 1000 "
            "are accepted: the dataset treats dev as a flag and always "
            "caps at 1000, so any other value would silently behave as "
            "1000. Omit for the full dataset."
        ),
    )
    parser.add_argument(
        "--observation-window-hours",
        type=float,
        default=0,
        help=(
            "Hours from each admission to collect labs/radiology notes. "
            "Default 0 means no cap: full stay through discharge."
        ),
    )
    parser.add_argument(
        "--drop-modality",
        action="append",
        choices=["labs", "notes"],
        default=None,
        help=(
            "Drop a modality's input fields at the model stage; repeat for "
            "both (but dropping everything is refused). labs removes labs "
            "and labs_mask, notes removes admission_note_times. Same task, "
            "same samples, same split, same seed: the cohort keeps every "
            "patient, and a patient with nothing left in the remaining "
            "modality stays as an empty sequence. Cohort selection, time "
            "origin, and splits are unchanged -- the task still reads every "
            "table -- so dropping notes still needs --note-root for --task "
            "notes_labs, and discharge timing still bounds the windows."
        ),
    )
    parser.add_argument(
        "--freeze-encoder",
        action="store_true",
        default=False,
        help=(
            "Freeze pretrained BERT text encoder weights and train only the "
            "downstream backbone (RNN/Transformer head + projection layer). "
        ),
    )
    parser.add_argument(
        "--cache-frozen-text",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Reuse frozen text-encoder [CLS] vectors across forwards "
            "(default on). Pass --no-cache-frozen-text for the cache-off arm "
            "of the A/B timing run."
        ),
    )
    parser.add_argument(
        "--max-frozen-text-cache",
        type=int,
        default=1_000_000,
        help="Maximum cached frozen [CLS] vectors; rows past the cap are re-encoded.",
    )
    parser.add_argument("--rnn-type", type=str, default="GRU")
    parser.add_argument("--rnn-layers", type=int, default=1)
    parser.add_argument("--bidirectional", action="store_true")

    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)

    parser.add_argument("--bottlenecks-n", type=int, default=4)
    parser.add_argument("--fusion-startidx", type=int, default=1)

    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=1.0,
        help="Gradient clipping max norm, same for every model.",
    )

    parser.add_argument(
        "--wandb",
        action="store_true",
        default=False,
        help="Log training/eval metrics to Weights & Biases.",
    )
    parser.add_argument("--wandb-project", type=str, default="pyhealth-mortality")
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument(
        "--wandb-run-name",
        type=str,
        default=None,
        help="Defaults to '{task}_{model}_seed{seed}' if unset.",
    )
    parser.add_argument(
        "--wandb-tags",
        type=str,
        default=None,
        help="Comma-separated wandb tags, e.g. 'labs,rnn'. Defaults to '{task},{model}' if unset.",
    )

    parser.add_argument(
        "--mamba-state-size",
        type=int,
        default=16,
        help="SSM state size for EHRMamba and JambaEHR blocks.",
    )
    parser.add_argument(
        "--mamba-conv-kernel",
        type=int,
        default=4,
        help="Causal conv kernel size for EHRMamba and JambaEHR blocks.",
    )
    parser.add_argument(
        "--jamba-transformer-layers",
        type=int,
        default=2,
        help="Number of Transformer (attention) layers in JambaEHR.",
    )
    parser.add_argument(
        "--jamba-mamba-layers",
        type=int,
        default=2,
        help="Number of Mamba (SSM) layers in JambaEHR.",
    )

    args = parser.parse_args(argv)

    # The spec lists --amp-dtype "bf16" and never mentions --use-amp, so
    # following it literally used to give a silently fp32 run while the
    # config claimed bf16.
    if args.amp_dtype is not None and not args.use_amp:
        parser.error(
            f"--amp-dtype {args.amp_dtype} was passed without --use-amp, so "
            "mixed precision would be off and the run would be fp32 while "
            "the config claimed otherwise. Pass --use-amp, or drop "
            "--amp-dtype."
        )
    if args.amp_dtype is None:
        args.amp_dtype = "bf16"

    if args.memory_snapshot_batches < 1:
        parser.error(
            f"--memory-snapshot-batches {args.memory_snapshot_batches} must "
            "be 1 or more."
        )

    # The dataset treats dev as a flag and hardcodes the 1000-patient cap,
    # so any other value would silently behave as --dev 1000. Refuse
    # rather than mislead; the dataset itself is left alone.
    if args.dev not in (0, 1000):
        parser.error(
            f"--dev {args.dev} is not supported. Only 0 (off, full "
            "dataset) and 1000 are accepted: the dataset caps at 1000 "
            "patients whatever positive value it gets, so any other value "
            "would silently behave as --dev 1000."
        )

    # A modality ablation must keep at least one input modality and may
    # only drop fields the task has. Checked here so a bad combination
    # fails before any dataset build.
    try:
        _check_drop_modality(args)
    except ValueError as exc:
        parser.error(str(exc))

    return args


def main(argv: Optional[list] = None) -> Path:
    """CLI entry point (``argv`` injectable for tests)."""
    args = parse_args(argv)
    return run(args)


if __name__ == "__main__":
    output_csv_path = main()
    print(f"Saved predictions to: {output_csv_path}")
