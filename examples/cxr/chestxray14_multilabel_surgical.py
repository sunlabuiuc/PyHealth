"""Federated class-heterogeneous learning on NIH ChestX-ray14.

Contributors: Rowan Emslie (remslie3@gatech.edu) and Tyler Hiatt
(thiatt3@gatech.edu), Georgia Tech CSE6250.

Paper: Kulkarni, Kanhere, Yi, Parekh. "From Isolation to Collaboration:
Federated Class-Heterogeneous Learning for Chest X-Ray Classification."
ML4H 2024, PMLR 259:623-635. https://proceedings.mlr.press/v259/kulkarni25a.html

This script simulates a federated network of hospitals that each annotate only
some of the 14 ChestX-ray14 findings, trains one
:class:`~pyhealth.models.SurgicalAggregationModel` per client, and compares
three ways of building the global model:

* ``vanilla``: unannotated findings are treated as negatives and the whole
  classifier head is averaged over all clients.
* ``partial_loss``: the loss covers only the client's own findings (Eq. 4),
  but the head is still averaged over all clients.
* ``surgical``: same loss, and each finding's head row is averaged only over
  the clients that annotate it (Eqs. 2-3).

The backbone is averaged over all clients (FedAvg) in every method.

Experiments (``--experiment``):

* ``shared``: number of shared classes (paper Sec. 2.4.1, H1 and H2).
  ``K`` clients of equal size; ``s`` classes are annotated by every client and
  the other ``14 - s`` are each annotated by exactly one client (round-robin).
  Shared classes are chosen by alternating down the prevalence ranking, so
  shared and unique classes both span common and rare findings.
* ``clients``: number of clients at a fixed number of shared classes.
* ``imbalance``: our extension. Two clients with size ratio 1:r and the same
  ownership, comparing a uniform and a size-weighted average of the head under
  surgical aggregation. The backbone average is kept uniform, so only the head
  rule changes.
* ``centralized``: one client with all data and all classes, a sanity check
  for the pipeline (the paper's NIH baseline reaches a mean AUROC of about 0.82
  after 150 epochs).

Protocol (paper Sec. 2.5): ImageNet DenseNet121, BCE, batch size 64, 224 x 224
inputs scaled to ImageNet statistics, random rotation, flip, zoom and
contrast, E = 1 local epoch per round, a head warm-up with the backbone frozen
(lr 5e-3) and then all weights trained (lr 5e-5). The global model of each
full-training round is scored by the mean over clients of its local validation
BCE on the client's own classes, and the best round is evaluated on the
held-out test set. Each client keeps its Adam state across rounds within a
phase. The backbone is averaged with FedAvg; the paper used FedBN+.
Defaults are reduced (few rounds, a subset of images) to fit one Colab GPU; see
``--help``.

Run without data (random images, about two minutes on a CPU)::

    python examples/cxr/chestxray14_multilabel_surgical.py --synthetic

Run on NIH ChestX-ray14 (``root`` holds ``Data_Entry_2017_v2020.csv`` and an
``images/`` folder; any subset of the 12 image archives works)::

    python examples/cxr/chestxray14_multilabel_surgical.py \\
        --root /content/nih --cache_dir /content/drive/MyDrive/cse6250/cache \\
        --out_dir /content/drive/MyDrive/cse6250/results --experiment shared

Each run writes a JSON file to ``--out_dir`` and is skipped if that file
exists, so an interrupted session can be resumed with the same command. After
every experiment the script writes ``summary_<experiment>.md`` and ``.csv`` with
mean AUROC (overall, shared, unique), 95% bootstrap intervals, and paired
t-tests across classes against surgical aggregation.
"""

import argparse
import copy
import json
import logging
import os
import tempfile
import time
from multiprocessing import Pool
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from pyhealth.datasets import ChestXray14Dataset, create_sample_dataset
from pyhealth.models import SurgicalAggregationModel
from pyhealth.models.surgical_aggregation import (
    aggregate_state_dicts,
    masked_bce_with_logits,
    surgical_aggregate,
)
from pyhealth.processors import MultiLabelProcessor

logger = logging.getLogger("surgical")

CLASSES = list(ChestXray14Dataset.classes)
NUM_CLASSES = len(CLASSES)
METHODS = {
    # method: (client loss mode, head aggregation)
    "vanilla": ("vanilla", "vanilla"),
    "partial_loss": ("masked", "partial_loss"),
    "surgical": ("masked", "surgical"),
}


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #


def _load_one(args: tuple[str, int]) -> np.ndarray:
    """Reads one image as grayscale and resizes it to a square uint8 array."""
    path, size = args
    with Image.open(path) as img:
        img = img.convert("L").resize((size, size), Image.BILINEAR)
        return np.asarray(img, dtype=np.uint8)


def load_nih(
    root: str, cache_dir: str, image_size: int, num_workers: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loads NIH ChestX-ray14 images present under ``root`` into a uint8 cache.

    Only images that exist in ``root/images`` are used, so any subset of the 12
    archives works. The resized images are saved once to ``cache_dir`` and
    memory-mapped afterwards.

    Args:
        root: Folder with ``Data_Entry_2017_v2020.csv`` (or
            ``Data_Entry_2017.csv``) and an ``images/`` folder.
        cache_dir: Folder for the resized image cache.
        image_size: Side length of the cached square images.
        num_workers: Processes used to decode the PNGs.

    Returns:
        Images ``(N, H, W)`` uint8, labels ``(N, 14)`` float32 in
        :data:`CLASSES` order, and patient ids ``(N,)``.
    """
    csv = os.path.join(root, "Data_Entry_2017_v2020.csv")
    if not os.path.isfile(csv):
        csv = os.path.join(root, "Data_Entry_2017.csv")
    df = pd.read_csv(csv)
    image_dir = os.path.join(root, "images")
    present = set(os.listdir(image_dir))
    df = df[df["Image Index"].isin(present)].sort_values("Image Index")
    df = df.reset_index(drop=True)
    if len(df) == 0:
        raise FileNotFoundError(f"No labelled PNGs found in {image_dir}.")

    findings = df["Finding Labels"].str.lower().str.split("|")
    labels = np.zeros((len(df), NUM_CLASSES), dtype=np.float32)
    for c, name in enumerate(CLASSES):
        labels[:, c] = findings.apply(lambda f, n=name: n in f).to_numpy()
    patients = df["Patient ID"].astype(str).to_numpy()

    os.makedirs(cache_dir, exist_ok=True)
    tag = f"nih_{len(df)}_{df['Image Index'].iloc[-1][:-4]}_{image_size}"
    cache = os.path.join(cache_dir, f"{tag}.npy")
    if not os.path.isfile(cache):
        logger.info("Caching %d images at %dpx to %s", len(df), image_size, cache)
        paths = [os.path.join(image_dir, f) for f in df["Image Index"]]
        start = time.time()
        with Pool(max(1, num_workers)) as pool:
            arrays = pool.map(_load_one, [(p, image_size) for p in paths], chunksize=64)
        tmp = cache + ".tmp.npy"
        np.save(tmp, np.stack(arrays))
        os.replace(tmp, cache)
        logger.info("Cached in %.0fs", time.time() - start)
    images = np.load(cache, mmap_mode="r")
    return images, labels, patients


def make_synthetic(
    num_images: int, image_size: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds a small learnable multilabel image set with NIH-like prevalence.

    Each class adds a fixed random pattern to the image of every positive
    sample, so a model can learn the classes and AUROC rises above 0.5.

    Args:
        num_images: Number of images.
        image_size: Side length of the square images.
        seed: Random seed.

    Returns:
        Images ``(N, H, W)`` uint8, labels ``(N, 14)`` float32 and patient ids.
    """
    rng = np.random.default_rng(seed)
    prevalence = np.linspace(0.35, 0.08, NUM_CLASSES)
    labels = (rng.random((num_images, NUM_CLASSES)) < prevalence).astype(np.float32)
    patterns = rng.normal(0, 1, (NUM_CLASSES, image_size, image_size))
    noise = rng.normal(0, 1, (num_images, image_size, image_size))
    x = noise + np.einsum("nc,chw->nhw", labels, patterns)
    x = (x - x.min()) / (x.max() - x.min())
    images = (x * 255).astype(np.uint8)
    patients = np.array([f"p{i // 2}" for i in range(num_images)])
    return images, labels, patients


def split_patients(
    patients: np.ndarray, fractions: tuple[float, float, float], seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Splits image indices into train/val/test with no patient in two splits.

    Args:
        patients: Patient id per image.
        fractions: Train, validation and test fractions of patients.
        seed: Random seed.

    Returns:
        Index arrays for train, validation and test.
    """
    unique = np.unique(patients)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    n_train = int(round(fractions[0] * len(unique)))
    n_val = int(round(fractions[1] * len(unique)))
    groups = (
        set(unique[:n_train]),
        set(unique[n_train : n_train + n_val]),
        set(unique[n_train + n_val :]),
    )
    return tuple(
        np.array([i for i, p in enumerate(patients) if p in g]) for g in groups
    )


def allocate_clients(
    idx: np.ndarray,
    labels: np.ndarray,
    patients: np.ndarray,
    sizes: list[float],
    seed: int,
) -> list[np.ndarray]:
    """Assigns patients to clients, keeping each client's label prevalence close.

    Patients are visited from the rarest finding to the most common and each is
    given to the client whose share of that finding is furthest below its target
    size, a greedy form of iterative stratification at patient level.

    Args:
        idx: Image indices to allocate.
        labels: ``(N, 14)`` labels of all images.
        patients: Patient id of all images.
        sizes: Relative client sizes, e.g. ``[1, 1, 1, 1]`` or ``[1, 10]``.
        seed: Random seed.

    Returns:
        One index array per client.
    """
    target = np.asarray(sizes, dtype=float) / sum(sizes)
    by_patient: dict[str, list[int]] = {}
    for i in idx:
        by_patient.setdefault(patients[i], []).append(i)
    keys = list(by_patient)
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    prevalence = labels[idx].sum(0) + 1.0
    pat_labels = {k: labels[by_patient[k]].max(0) for k in keys}

    def rarest(k: str) -> float:
        pos = np.flatnonzero(pat_labels[k])
        return prevalence[pos].min() if len(pos) else np.inf

    keys.sort(key=rarest)
    class_counts = np.zeros((len(sizes), NUM_CLASSES))
    image_counts = np.zeros(len(sizes))
    out: list[list[int]] = [[] for _ in sizes]
    for k in keys:
        pos = np.flatnonzero(pat_labels[k])
        if len(pos):
            c = pos[np.argmin(prevalence[pos])]
            share = class_counts[:, c] / max(class_counts[:, c].sum(), 1.0)
        else:
            share = image_counts / max(image_counts.sum(), 1.0)
        fill = image_counts / max(image_counts.sum(), 1.0)
        client = int(np.lexsort((fill - target, share - target))[0])
        out[client].extend(by_patient[k])
        class_counts[client] += pat_labels[k] * len(by_patient[k])
        image_counts[client] += len(by_patient[k])
    return [np.array(sorted(o)) for o in out]


def assign_ownership(
    train_labels: np.ndarray, num_clients: int, num_shared: int
) -> tuple[list[list[str]], list[str]]:
    """Chooses which client annotates which class.

    Classes are ranked by training prevalence and the shared set is taken by
    alternating from the most and least common ends of the ranking. Every
    client owns the shared classes; the rest are dealt round-robin, in
    prevalence order, as classes unique to one client.

    Args:
        train_labels: ``(N, 14)`` training labels.
        num_clients: Number of clients.
        num_shared: Number of classes annotated by every client.

    Returns:
        The class names owned by each client, and the shared class names.
    """
    order = list(np.argsort(-train_labels.sum(0), kind="stable"))
    alternating = []
    lo, hi = 0, len(order) - 1
    while lo <= hi:
        alternating.append(order[lo])
        if lo != hi:
            alternating.append(order[hi])
        lo, hi = lo + 1, hi - 1
    shared = alternating[:num_shared]
    rest = [c for c in order if c not in shared]
    owned = [[CLASSES[c] for c in shared] for _ in range(num_clients)]
    for j, c in enumerate(rest):
        owned[j % num_clients].append(CLASSES[c])
    return owned, [CLASSES[c] for c in shared]


class CXRDataset(Dataset):
    """Tensors for :class:`SurgicalAggregationModel` from a uint8 image array.

    Args:
        images: ``(N, H, W)`` uint8 images (may be memory-mapped).
        labels: ``(N, 14)`` labels.
        idx: The indices of this split or client.
        augment: Whether to apply random rotation, flip, zoom and contrast.
    """

    def __init__(
        self, images: np.ndarray, labels: np.ndarray, idx: np.ndarray, augment: bool
    ):
        self.images, self.labels, self.idx = images, labels, idx
        self.augment = (
            v2.Compose(
                [
                    v2.RandomHorizontalFlip(),
                    v2.RandomAffine(degrees=10, scale=(0.9, 1.1)),
                    v2.ColorJitter(contrast=0.2),
                ]
            )
            if augment
            else None
        )

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        j = self.idx[i]
        x = torch.from_numpy(np.array(self.images[j])).unsqueeze(0)
        if self.augment is not None:
            x = self.augment(x)
        return {
            "image": x.float() / 255.0,
            "labels": torch.from_numpy(self.labels[j].copy()),
        }


# --------------------------------------------------------------------------- #
# Federated training
# --------------------------------------------------------------------------- #


def reference_dataset(work_dir: str):
    """A one-sample SampleDataset that fixes the 14-class head vocabulary."""
    path = os.path.join(work_dir, "ref.png")
    Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(path)
    return create_sample_dataset(
        samples=[{"patient_id": "p0", "visit_id": "v0", "image": path, "labels": []}],
        input_schema={"image": "image"},
        output_schema={"labels": "multilabel"},
        output_processors={"labels": MultiLabelProcessor(labels=CLASSES)},
        dataset_name="surgical_reference",
    )


def set_backbone_trainable(model: SurgicalAggregationModel, trainable: bool) -> None:
    """Freezes or unfreezes everything except the classifier head."""
    for name, p in model.named_parameters():
        p.requires_grad = trainable or name.startswith(model.head_prefix)


def train_one_epoch(
    model: SurgicalAggregationModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    amp: bool,
) -> float:
    """Trains a client for one local epoch and returns its mean loss.

    While the backbone is frozen (head warm-up), its batch-norm layers stay in
    inference mode, as for frozen layers in TensorFlow, which the authors used.
    """
    model.train()
    backbone_frozen = not any(
        p.requires_grad
        for name, p in model.named_parameters()
        if not name.startswith(model.head_prefix)
    )
    if backbone_frozen:
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
    total, n = 0.0, 0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(model.device.type, enabled=amp):
            loss = model(**batch)["loss"]
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * len(batch["labels"])
        n += len(batch["labels"])
    return total / max(n, 1)


@torch.no_grad()
def predict(
    model: SurgicalAggregationModel, loader: DataLoader, amp: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Returns logits and labels of ``model`` on ``loader``."""
    model.eval()
    logits, labels = [], []
    for batch in loader:
        with torch.autocast(model.device.type, enabled=amp):
            logits.append(model(**batch)["logit"].float().cpu())
        labels.append(batch["labels"])
    return torch.cat(logits).numpy(), torch.cat(labels).numpy()


def mean_local_val_bce(
    model: SurgicalAggregationModel,
    loaders: list[DataLoader],
    owned: torch.Tensor,
    amp: bool,
) -> float:
    """Mean over clients of the global model's BCE on each client's validation
    data and classes (the paper's convergence criterion)."""
    losses = []
    for k, loader in enumerate(loaders):
        logits, labels = predict(model, loader, amp)
        losses.append(
            masked_bce_with_logits(
                torch.from_numpy(logits), torch.from_numpy(labels), owned[k]
            ).item()
        )
    return float(np.mean(losses))


def aggregate(
    clients: list[SurgicalAggregationModel], head_method: str, head_weights: Any
) -> dict[str, torch.Tensor]:
    """Uniform FedAvg of the backbone plus the chosen head rule.

    ``head_weights`` (per-client weights or None) only changes the head average,
    so the imbalance extension varies the head rule alone.
    """
    state = SurgicalAggregationModel.aggregate(clients, method=head_method)
    if head_weights is not None:
        prefix = clients[0].head_prefix
        heads = [c.get_head() for c in clients]
        owned = torch.stack([c.owned.detach().cpu() for c in clients])
        w_key, b_key = f"{prefix}.weight", f"{prefix}.bias"
        if head_method == "surgical":
            state[w_key], state[b_key] = surgical_aggregate(
                [h[0].cpu() for h in heads],
                [h[1].cpu() for h in heads],
                owned,
                head_weights,
            )
        else:
            weighted = aggregate_state_dicts(
                [{w_key: h[0].cpu(), b_key: h[1].cpu()} for h in heads],
                owned,
                prefix,
                method=head_method,
                weights=head_weights,
            )
            state[w_key], state[b_key] = weighted[w_key], weighted[b_key]
    return state


def run_federated(
    cfg: argparse.Namespace,
    data: tuple[np.ndarray, np.ndarray, np.ndarray],
    splits: tuple[np.ndarray, np.ndarray, np.ndarray],
    num_clients: int,
    num_shared: int,
    sizes: list[float],
    method: str,
    head_weighting: str,
    ref_dataset,
) -> dict[str, Any]:
    """Trains one federated configuration and evaluates its best global model.

    Args:
        cfg: Parsed command-line options.
        data: Images, labels and patient ids.
        splits: Train, validation and test index arrays.
        num_clients: Number of clients K.
        num_shared: Number of classes owned by every client.
        sizes: Relative client sizes.
        method: ``"vanilla"``, ``"partial_loss"`` or ``"surgical"``.
        head_weighting: ``"uniform"`` or ``"size"`` (weights by client size).
        ref_dataset: SampleDataset fixing the class vocabulary.

    Returns:
        A JSON-serializable result record.
    """
    images, labels, patients = data
    train_idx, val_idx, test_idx = splits
    device = torch.device(cfg.device)
    amp = cfg.amp and device.type == "cuda"
    seed = cfg.seed

    client_train = allocate_clients(train_idx, labels, patients, sizes, seed)
    client_val = allocate_clients(val_idx, labels, patients, sizes, seed + 1)
    owned_names, shared = assign_ownership(labels[train_idx], num_clients, num_shared)
    loss_mode, head_method = METHODS[method]

    torch.manual_seed(seed)
    template = SurgicalAggregationModel(
        ref_dataset,
        model_name=cfg.model_name,
        model_config={"weights": "DEFAULT" if cfg.pretrained else None},
        loss_mode=loss_mode,
    ).to(device)
    clients = []
    for k in range(num_clients):
        client = copy.deepcopy(template)
        client.set_owned_classes(owned_names[k])
        clients.append(client)
    owned = torch.stack([c.owned.detach().cpu() for c in clients])

    def loader(idx: np.ndarray, train: bool) -> DataLoader:
        return DataLoader(
            CXRDataset(images, labels, idx, augment=train and cfg.augment),
            batch_size=cfg.batch_size,
            shuffle=train,
            num_workers=cfg.num_workers,
            pin_memory=device.type == "cuda",
            drop_last=train and len(idx) > cfg.batch_size,
        )

    train_loaders = [loader(i, True) for i in client_train]
    val_loaders = [loader(i, False) for i in client_val]
    test_loader = loader(test_idx, False)
    head_weights = (
        [float(len(i)) for i in client_train] if head_weighting == "size" else None
    )

    global_model = template
    best = {"val_bce": np.inf, "round": -1, "state": None}
    history = []
    total_rounds = cfg.warmup_rounds + cfg.rounds
    optimizers: list[torch.optim.Optimizer] = []
    scalers = [torch.amp.GradScaler(device.type, enabled=amp) for _ in clients]
    for rnd in range(total_rounds):
        warm = rnd < cfg.warmup_rounds
        if rnd in (0, cfg.warmup_rounds):  # new phase: freeze/unfreeze, new lr
            for c in clients:
                set_backbone_trainable(c, trainable=not warm)
            lr = cfg.warmup_lr if warm else cfg.lr
            optimizers = [
                torch.optim.Adam([p for p in c.parameters() if p.requires_grad], lr=lr)
                for c in clients
            ]
        start = time.time()
        losses = [
            train_one_epoch(c, tl, opt, sc, amp)
            for c, tl, opt, sc in zip(clients, train_loaders, optimizers, scalers)
        ]
        state = aggregate(clients, head_method, head_weights)
        for c in clients:
            c.load_state_dict(state, strict=False)
        global_model.load_state_dict(state, strict=False)
        val_bce = mean_local_val_bce(global_model, val_loaders, owned, amp)
        history.append(
            {
                "round": rnd,
                "phase": "warmup" if warm else "full",
                "train_loss": float(np.mean(losses)),
                "val_bce": val_bce,
                "seconds": round(time.time() - start, 1),
            }
        )
        logger.info(
            "  round %d/%d (%s) train %.4f val %.4f  %.0fs",
            rnd + 1,
            total_rounds,
            history[-1]["phase"],
            history[-1]["train_loss"],
            val_bce,
            history[-1]["seconds"],
        )
        # Warm-up only initializes the heads, so select among full-training
        # rounds (warm-up rounds count only when there is no full round).
        eligible = not warm or cfg.rounds == 0
        if eligible and val_bce < best["val_bce"]:
            best = {
                "val_bce": val_bce,
                "round": rnd,
                "state": {k: v.detach().cpu().clone() for k, v in state.items()},
            }

    global_model.load_state_dict(best["state"], strict=False)
    logits, y_true = predict(global_model, test_loader, amp)
    unique = [c for c in CLASSES if c not in shared]
    return {
        "method": method,
        "num_clients": num_clients,
        "num_shared": num_shared,
        "sizes": sizes,
        "head_weighting": head_weighting,
        "shared_classes": shared,
        "unique_classes": unique,
        "owned": owned_names,
        "client_train_images": [int(len(i)) for i in client_train],
        "client_positives": [
            labels[i].sum(0).astype(int).tolist() for i in client_train
        ],
        "best_round": best["round"],
        "best_val_bce": best["val_bce"],
        "history": history,
        "test": evaluate(logits, y_true, patients[test_idx], shared, cfg),
    }


# --------------------------------------------------------------------------- #
# Metrics and reporting
# --------------------------------------------------------------------------- #


def _per_class_auroc(y_true: np.ndarray, scores: np.ndarray) -> list[float]:
    """AUROC per class; NaN where a class has a single label value."""
    out = []
    for c in range(y_true.shape[1]):
        y = y_true[:, c]
        out.append(
            float(roc_auc_score(y, scores[:, c])) if 0 < y.sum() < len(y) else np.nan
        )
    return out


def evaluate(
    logits: np.ndarray,
    y_true: np.ndarray,
    patients: np.ndarray,
    shared: list[str],
    cfg: argparse.Namespace,
) -> dict[str, Any]:
    """Mean AUROC overall and on shared/unique classes, with 95% intervals from
    a bootstrap over test patients."""
    shared_idx = [CLASSES.index(c) for c in shared]
    unique_idx = [i for i in range(NUM_CLASSES) if i not in shared_idx]

    def summary(auc: list[float]) -> dict[str, float]:
        a = np.asarray(auc)
        return {
            "mean_auroc": float(np.nanmean(a)),
            "shared_auroc": float(np.nanmean(a[shared_idx])) if shared_idx else np.nan,
            "unique_auroc": float(np.nanmean(a[unique_idx])) if unique_idx else np.nan,
        }

    per_class = _per_class_auroc(y_true, logits)
    result: dict[str, Any] = {"per_class_auroc": dict(zip(CLASSES, per_class))}
    result.update(summary(per_class))

    rng = np.random.default_rng(cfg.seed)
    groups: dict[str, list[int]] = {}
    for i, p in enumerate(patients):
        groups.setdefault(p, []).append(i)
    members = list(groups.values())
    boots = {k: [] for k in ("mean_auroc", "shared_auroc", "unique_auroc")}
    for _ in range(cfg.bootstrap):
        pick = rng.integers(0, len(members), len(members))
        rows = np.concatenate([members[j] for j in pick])
        s = summary(_per_class_auroc(y_true[rows], logits[rows]))
        for k in boots:
            boots[k].append(s[k])
    for k, values in boots.items():
        v = np.asarray(values, dtype=float)
        v = v[~np.isnan(v)]
        result[f"{k}_ci"] = (
            [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            if len(v)
            else [np.nan, np.nan]
        )
    return result


def write_summary(out_dir: str, experiment: str) -> pd.DataFrame:
    """Collects the run files of one experiment into ``summary_<experiment>``
    Markdown and CSV tables, with paired t-tests (over classes) against
    surgical aggregation in the same setting."""
    from scipy.stats import ttest_rel

    rows = []
    for f in sorted(os.listdir(out_dir)):
        if not (f.startswith(experiment + "__") and f.endswith(".json")):
            continue
        with open(os.path.join(out_dir, f)) as fh:
            r = json.load(fh)
        t = r["test"]
        rows.append(
            {
                "run": f[:-5],
                "method": r["method"],
                "K": r["num_clients"],
                "shared": r["num_shared"],
                "sizes": ":".join(f"{s:g}" for s in r["sizes"]),
                "head": r["head_weighting"],
                "mean_auroc": t["mean_auroc"],
                "mean_ci": "[{:.3f}, {:.3f}]".format(*t["mean_auroc_ci"]),
                "shared_auroc": t["shared_auroc"],
                "unique_auroc": t["unique_auroc"],
                "best_round": r["best_round"],
                "_per_class": [t["per_class_auroc"][c] for c in CLASSES],
            }
        )
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    setting = ["K", "shared", "sizes"]
    p_values = []
    for _, row in df.iterrows():
        ref = df[
            (df[setting] == row[setting]).all(axis=1)
            & (df["method"] == "surgical")
            & (df["head"] == "uniform")
        ]
        if len(ref) == 0 or ref.iloc[0]["run"] == row["run"]:
            p_values.append(np.nan)
            continue
        a = np.asarray(row["_per_class"], dtype=float)
        b = np.asarray(ref.iloc[0]["_per_class"], dtype=float)
        keep = ~(np.isnan(a) | np.isnan(b))
        p_values.append(
            float(ttest_rel(a[keep], b[keep]).pvalue) if keep.sum() > 1 else np.nan
        )
    df["p_vs_surgical"] = p_values
    df = df.drop(columns="_per_class").sort_values(setting + ["method", "head"])
    df.to_csv(os.path.join(out_dir, f"summary_{experiment}.csv"), index=False)
    table = df.drop(columns="run")
    try:
        text = table.to_markdown(index=False, floatfmt=".3f")
    except ImportError:  # pandas needs the optional ``tabulate`` package
        text = table.to_string(index=False, float_format="%.3f")
    with open(os.path.join(out_dir, f"summary_{experiment}.md"), "w") as fh:
        fh.write(text + "\n")
    return df


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def plan_runs(cfg: argparse.Namespace) -> list[dict[str, Any]]:
    """Lists the configurations of the chosen experiment."""
    if cfg.experiment == "shared":
        return [
            dict(
                num_clients=cfg.num_clients,
                num_shared=s,
                ratio=1.0,
                method=m,
                head="uniform",
            )
            for s in cfg.shared
            for m in cfg.methods
        ]
    if cfg.experiment == "clients":
        return [
            dict(
                num_clients=k,
                num_shared=cfg.fixed_shared,
                ratio=1.0,
                method=m,
                head="uniform",
            )
            for k in cfg.clients
            for m in cfg.methods
        ]
    if cfg.experiment == "imbalance":
        return [
            dict(
                num_clients=2,
                num_shared=cfg.fixed_shared,
                ratio=r,
                method="surgical",
                head=h,
            )
            for r in cfg.ratios
            for h in ("uniform", "size")
        ]
    return [
        dict(
            num_clients=1,
            num_shared=NUM_CLASSES,
            ratio=1.0,
            method="surgical",
            head="uniform",
        )
    ]


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--synthetic", action="store_true", help="Small random data; ~2 min on CPU."
    )
    p.add_argument(
        "--root", default="./chestxray14", help="NIH folder with CSV + images/."
    )
    p.add_argument("--cache_dir", default="./cache")
    p.add_argument("--out_dir", default="./surgical_results")
    p.add_argument(
        "--experiment",
        default="shared",
        choices=("shared", "clients", "imbalance", "centralized"),
    )
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    p.add_argument("--num_clients", type=int, default=4)
    p.add_argument("--shared", type=int, nargs="+", default=[0, 7, 14])
    p.add_argument("--clients", type=int, nargs="+", default=[2, 3, 4])
    p.add_argument("--fixed_shared", type=int, default=7)
    p.add_argument("--ratios", type=float, nargs="+", default=[1.0, 10.0])
    p.add_argument("--max_images", type=int, default=0, help="0 = all images found.")
    p.add_argument("--warmup_rounds", type=int, default=1)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--warmup_lr", type=float, default=5e-3)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--image_size", type=int, default=224)
    p.add_argument("--model_name", default="densenet121")
    p.add_argument("--no_pretrained", dest="pretrained", action="store_false")
    p.add_argument("--no_amp", dest="amp", action="store_false")
    p.add_argument("--no_augment", dest="augment", action="store_false")
    p.add_argument("--bootstrap", type=int, default=200)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cfg = p.parse_args()
    if cfg.synthetic:
        # Fixed-position synthetic patterns: augmentation would scramble them.
        cfg.image_size, cfg.batch_size, cfg.pretrained = 32, 16, False
        cfg.rounds, cfg.warmup_rounds, cfg.bootstrap, cfg.augment = 4, 1, 20, False
        cfg.shared, cfg.lr, cfg.num_workers = [0, 14], 1e-3, 0
        cfg.out_dir = os.path.join(cfg.out_dir, "synthetic")
    return cfg


def main() -> None:
    """Runs the chosen experiment and writes the per-run files and summary."""
    cfg = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    os.makedirs(cfg.out_dir, exist_ok=True)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    if cfg.device == "cpu" and not cfg.synthetic:
        logger.warning("No GPU: each training round takes ~30+ min on CPU.")
    if cfg.synthetic:
        data = make_synthetic(600, cfg.image_size, cfg.seed)
    else:
        data = load_nih(
            cfg.root, cfg.cache_dir, cfg.image_size, max(cfg.num_workers, 2)
        )
    images, labels, patients = data
    valid = np.arange(len(labels))
    if cfg.max_images and cfg.max_images < len(labels):
        # Random subsample of whole patients, so the splits stay patient-disjoint.
        counts = pd.Series(patients).value_counts()
        order = counts.sample(frac=1.0, random_state=cfg.seed)
        chosen = set(order.index[: int((order.cumsum() < cfg.max_images).sum()) + 1])
        valid = np.flatnonzero(pd.Series(patients).isin(chosen).to_numpy())
    splits = split_patients(patients[valid], (0.7, 0.1, 0.2), cfg.seed)
    splits = tuple(valid[s] for s in splits)
    logger.info(
        "Images: train %d, val %d, test %d; positives per class in train: %s",
        *(len(s) for s in splits),
        dict(zip(CLASSES, labels[splits[0]].sum(0).astype(int).tolist())),
    )

    with tempfile.TemporaryDirectory() as work_dir:
        ref = reference_dataset(work_dir)
        for run in plan_runs(cfg):
            sizes = [1.0] * run["num_clients"]
            if run["num_clients"] == 2:
                sizes = [1.0, run["ratio"]]
            name = "{}__K{}_s{}_r{:g}_{}_{}".format(
                cfg.experiment,
                run["num_clients"],
                run["num_shared"],
                run["ratio"],
                run["method"],
                run["head"],
            )
            path = os.path.join(cfg.out_dir, name + ".json")
            if os.path.isfile(path):
                logger.info("Skipping %s (done)", name)
                continue
            logger.info("Running %s", name)
            start = time.time()
            result = run_federated(
                cfg,
                data,
                splits,
                run["num_clients"],
                run["num_shared"],
                sizes,
                run["method"],
                run["head"],
                ref,
            )
            result["seconds"] = round(time.time() - start, 1)
            result["config"] = {k: v for k, v in vars(cfg).items() if k != "device"}
            with open(path + ".tmp", "w") as fh:
                json.dump(result, fh, indent=1, default=float)
            os.replace(path + ".tmp", path)
            t = result["test"]
            logger.info(
                "%s: mean AUROC %.3f (shared %.3f, unique %.3f) in %.0fs",
                name,
                t["mean_auroc"],
                t["shared_auroc"],
                t["unique_auroc"],
                result["seconds"],
            )
        ref.close()

    summary = write_summary(cfg.out_dir, cfg.experiment)
    if len(summary):
        print(summary.drop(columns="run").to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
