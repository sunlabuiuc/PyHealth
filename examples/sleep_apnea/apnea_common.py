"""Shared setup for the sleep apnea training, evaluation and ablation scripts.

Contributors:
    Kyle Tanis (kjtanis2@illinois.edu)
    Emma Kong (ekong5@illinois.edu)
    Irfan Hussain (irfanh2@illinois.edu)

Paper:
    Fayyaz, H., Strang, A. and Beheshti, R. "Bringing At-home Pediatric Sleep
    Apnea Testing Closer to Reality: A Multi-modal Transformer Approach."
    Proceedings of the Machine Learning for Healthcare Conference, PMLR
    219:167-185, 2023. https://proceedings.mlr.press/v219/fayyaz23a.html

``train_eval.py`` writes a ``run.json`` with everything needed to rebuild a
run (dataset, task settings, split, model), and ``run_ablations.py`` reads it
back, so both scripts see the same patients in the same split.
"""

import importlib
import json
import math
import zlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from pyhealth.datasets import (
    CHATDataset,
    NCHSleepDataset,
    SampleDataset,
    get_dataloader,
    split_by_patient,
)
from pyhealth.metrics import binary_metrics_fn
from pyhealth.models.apnea_transformer import ChannelNormalization
from pyhealth.tasks import SleepApneaDetection
from pyhealth.tasks.sleep_apnea_ablations import (
    AddNoise,
    ComposeAblations,
    DropModalities,
    FillValue,
    MaskSegments,
    PermuteTime,
    SignalAblation,
)
from pyhealth.trainer import Trainer

DATASETS = {"chat": CHATDataset, "nch": NCHSleepDataset}

# An ablation: (signal, generator) -> corrupted signal.
Ablation = Callable[[torch.Tensor, torch.Generator | None], torch.Tensor]

# Default data: the mock studies of make_mock_apnea_data.py --out .../tiny.
MOCK_ROOT = Path("examples/sleep_apnea/tiny/raw")

# The paper reports F1 and AUROC; the rest help read imbalanced test sets.
METRICS = ("roc_auc", "pr_auc", "f1", "accuracy", "balanced_accuracy")


@dataclass
class RunConfig:
    """Everything needed to rebuild a run's data split and model.

    Attributes:
        dataset: ``"chat"`` or ``"nch"``.
        root: Root folder of the dataset download.
        cache_dir: Folder for PyHealth's processed copies of the dataset
            (event table and task windows), or None for PyHealth's default
            under the user's home folder. For real NSRR data, put it in
            storage covered by the data use agreement.
        modalities: Task modalities, a subset of
            ``("eog", "eeg", "resp", "spo2", "co2", "ecg")``.
        sampling_rate: Task output rate in Hz.
        window_seconds: Task window length in seconds.
        min_ahi: Leave out studies with a lower apnea-hypopnea index.
        fill_missing: Fill missing modalities with zeros instead of
            skipping the study.
        require_modalities: Skip studies lacking any of these modalities,
            even ones not in ``modalities``, so several modality sets keep
            the same studies; see ``SleepApneaDetection``.
        split: Train, validation and test shares of the patients.
        seed: Seed of the patient split and of training.
        model: Model class as ``"module:ClassName"``.
        model_kwargs: Keyword arguments of the model, besides the dataset.
        batch_size: Batch size of every loader.
        train_ablation: Ablation specs applied to training batches, if any.
        ablation_fill: Fill of dropped and masked channels, ``"mean"`` or
            ``"zero"``; see :func:`ablation_fill`.
    """

    dataset: str = "chat"
    root: str = str(MOCK_ROOT / "chat")
    cache_dir: str | None = None
    modalities: list[str] = field(
        default_factory=lambda: ["eog", "eeg", "resp", "spo2", "co2", "ecg"]
    )
    sampling_rate: float = 64.0
    window_seconds: int = 30
    min_ahi: float | None = None
    fill_missing: bool = False
    require_modalities: list[str] = field(default_factory=list)
    split: list[float] = field(default_factory=lambda: [0.6, 0.2, 0.2])
    seed: int = 598
    model: str = "pyhealth.models:ApneaTransformer"
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    batch_size: int = 64
    train_ablation: list[str] = field(default_factory=list)
    ablation_fill: str = "mean"

    def save(self, path: Path) -> None:
        """Write the config as JSON to ``path``."""
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> "RunConfig":
        """Read a config written by :meth:`save`."""
        return cls(**json.loads(path.read_text()))

    def task(self) -> SleepApneaDetection:
        """The task with this run's settings."""
        return SleepApneaDetection(
            modalities=self.modalities,
            sampling_rate=self.sampling_rate,
            window_seconds=self.window_seconds,
            min_ahi=self.min_ahi,
            fill_missing=self.fill_missing,
            require_modalities=self.require_modalities,
        )


def load_splits(
    config: RunConfig,
) -> tuple[SleepApneaDetection, SampleDataset, SampleDataset, SampleDataset]:
    """Build the window samples and split them by patient.

    Studies of one patient are related (CHAT follow-ups, NCH repeat
    studies), so whole patients go to one part.

    Args:
        config: The run's settings.

    Returns:
        The task and the train, validation and test sample datasets.

    Raises:
        ValueError: If the dataset name is unknown or a part has no samples.
    """
    if config.dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {sorted(DATASETS)}.")
    task = config.task()
    base = DATASETS[config.dataset](root=config.root, cache_dir=config.cache_dir)
    samples = base.set_task(task)
    parts = split_by_patient(samples, config.split, seed=config.seed)
    for name, part in zip(("train", "validation", "test"), parts):
        if len(part) == 0:
            raise ValueError(
                f"The {name} part has no samples; use more patients or other "
                f"split shares than {config.split}."
            )
    return task, *parts


def build_model(config: RunConfig, dataset: SampleDataset) -> torch.nn.Module:
    """Instantiate ``config.model`` on ``dataset``.

    Args:
        config: The run's settings; ``model`` is ``"module:ClassName"``.
        dataset: A sample dataset, passed as the model's ``dataset``.

    Returns:
        The model.
    """
    module_name, _, class_name = config.model.partition(":")
    if not class_name:
        raise ValueError(f"model must be 'module:ClassName', got {config.model!r}.")
    model_class = getattr(importlib.import_module(module_name), class_name)
    return model_class(dataset=dataset, **config.model_kwargs)


class AblatedLoader:
    """A data loader whose batches have an ablation applied to ``signal``.

    Each pass draws from one generator seeded at creation, so iterating a
    fresh ``AblatedLoader`` over an unshuffled loader gives the same
    corrupted batches every time.

    Args:
        loader: The loader to wrap.
        ablation: Callable ``(signal, generator) -> signal``, e.g. one from
            :mod:`pyhealth.tasks.sleep_apnea_ablations`, or None for none.
        seed: Seed of the ablation's random generator.
    """

    def __init__(
        self, loader: DataLoader, ablation: Ablation | None, seed: int = 0
    ) -> None:
        self.loader = loader
        self.ablation = ablation
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        """Number of batches, as in the wrapped loader."""
        return len(self.loader)

    def __getattr__(self, name: str) -> Any:
        """Other attributes (``batch_size``, ``dataset``...) of the loader."""
        if name == "loader":
            raise AttributeError(name)
        return getattr(self.loader, name)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Yield the loader's batches with the ablation applied to ``signal``."""
        for batch in self.loader:
            if self.ablation is not None:
                batch = dict(batch)
                batch["signal"] = self.ablation(batch["signal"], self.generator)
            yield batch


def make_loader(
    dataset: SampleDataset, config: RunConfig, shuffle: bool = False
) -> DataLoader:
    """A PyHealth data loader with the run's batch size and seed."""
    return get_dataloader(
        dataset, batch_size=config.batch_size, shuffle=shuffle, seed=config.seed
    )


def evaluate(trainer: Trainer, loader: DataLoader | AblatedLoader) -> dict[str, float]:
    """Score a model on a loader, tolerating a test set with one class.

    AUROC and AUPRC are undefined when the test windows are all one class,
    which happens on small mock splits; they are reported as NaN instead of
    stopping the run.

    Args:
        trainer: A trainer holding the model.
        loader: The loader to score, possibly an :class:`AblatedLoader`.

    Returns:
        The metrics in :data:`METRICS`, plus ``loss``, ``n_windows`` and
        ``positive_rate``.
    """
    y_true, y_prob, loss = trainer.inference(loader)
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob).ravel()
    has_both = len(np.unique(y_true)) == 2
    names = [m for m in METRICS if has_both or m not in ("roc_auc", "pr_auc")]
    scores = binary_metrics_fn(y_true, y_prob, metrics=names)
    scores = {name: float(scores.get(name, math.nan)) for name in METRICS}
    scores["loss"] = float(loss)
    scores["positive_rate"] = float(y_true.mean()) if len(y_true) else math.nan
    scores["n_windows"] = len(y_true)
    return scores


ABLATION_SPEC_HELP = (
    "kind:modalities[:value], modalities joined with '+'. Kinds: "
    "drop:eeg+eog (replace the modality with the fill value), "
    "mask:spo2+ecg:0.25 (replace 25% of 1 s segments with the fill value), "
    "noise:resp:0 (Gaussian noise at 0 dB SNR), permute:spo2[:5] "
    "(shuffle segments of 5 s, default 1 s in time)."
)

FILL_MODES = ("mean", "zero")
FILL_HELP = (
    "What dropped and masked channels are filled with: 'mean' (default), each "
    "channel's training mean, so a missing channel looks average to a model "
    "that standardizes its input; 'zero', a reading of 0 in the channel's "
    "units (for SpO2 far outside the recorded range)."
)


def ablation_fill(
    mode: str, model: torch.nn.Module, train: SampleDataset, config: RunConfig
) -> float | torch.Tensor:
    """The fill value of dropped and masked channels for a run.

    With ``"mean"``, a model that stores per-channel statistics (such as
    ``ApneaTransformer``'s ``normalization.mean``) supplies them, so a filled
    channel is exactly 0 after the model standardizes it. For other models
    the means are computed from the training windows.

    Args:
        mode: ``"mean"`` or ``"zero"``.
        model: The run's model, after its checkpoint is loaded.
        train: The training windows.
        config: The run's settings.

    Returns:
        0.0, or one mean per channel of the task, in channel order.

    Raises:
        ValueError: If ``mode`` is unknown.
    """
    if mode == "zero":
        return 0.0
    if mode != "mean":
        raise ValueError(f"fill mode must be one of {FILL_MODES}, got {mode!r}.")
    normalization = getattr(model, "normalization", None)
    if isinstance(getattr(normalization, "mean", None), torch.Tensor):
        return normalization.mean.detach().cpu().reshape(-1)
    stats = ChannelNormalization(len(config.task().channel_names))
    stats.fit(batch["signal"] for batch in make_loader(train, config))
    return stats.mean.reshape(-1)


def parse_ablation(
    spec: str, task: SleepApneaDetection, fill_value: FillValue = 0.0
) -> SignalAblation:
    """Build an ablation from a spec such as ``"mask:spo2+ecg:0.25"``.

    Args:
        spec: ``kind:modalities[:value]``; see :data:`ABLATION_SPEC_HELP`.
        task: The task whose windows are corrupted.
        fill_value: Fill of the ``drop`` and ``mask`` kinds: one number, or
            one per channel of the task (see :func:`ablation_fill`).

    Returns:
        The ablation.

    Raises:
        ValueError: If the spec is malformed or its kind is unknown.
    """
    kind, _, rest = spec.partition(":")
    modalities, _, value = rest.partition(":")
    names = [m for m in modalities.split("+") if m]
    try:
        if kind == "drop" and not value:
            return DropModalities(task, names, fill_value=fill_value)
        if kind == "mask" and value:
            return MaskSegments(
                task, names, missing_ratio=float(value), fill_value=fill_value
            )
        if kind == "noise" and value:
            return AddNoise(task, names, snr_db=float(value))
        if kind == "permute":
            return PermuteTime(task, names, segment_seconds=float(value or 1.0))
    except ValueError as err:
        raise ValueError(f"Bad ablation {spec!r}: {err}") from err
    raise ValueError(f"Bad ablation {spec!r}; expected {ABLATION_SPEC_HELP}")


def parse_ablations(
    specs: Sequence[str], task: SleepApneaDetection, fill_value: FillValue = 0.0
) -> ComposeAblations | None:
    """Compose the ablations of several specs, or None for none.

    Args:
        specs: Ablation specs; see :data:`ABLATION_SPEC_HELP`.
        task: The task whose windows are corrupted.
        fill_value: Fill of the ``drop`` and ``mask`` kinds.

    Returns:
        The composed ablations, or None when ``specs`` is empty.
    """
    if not specs:
        return None
    return ComposeAblations([parse_ablation(s, task, fill_value) for s in specs])


def stable_seed(*parts: object) -> int:
    """A seed that depends only on ``parts``, stable across runs and machines."""
    return zlib.crc32("|".join(map(str, parts)).encode())


def format_table(rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> str:
    """Render rows as a plain-text table, numbers to three decimals."""

    def cell(value: object) -> str:
        if isinstance(value, float):
            return "nan" if math.isnan(value) else f"{value:.3f}"
        return str(value)

    table = [list(columns)] + [[cell(row.get(c, "")) for c in columns] for row in rows]
    widths = [max(len(r[i]) for r in table) for i in range(len(columns))]
    lines = ["  ".join(v.ljust(w) for v, w in zip(r, widths)) for r in table]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(lines)
