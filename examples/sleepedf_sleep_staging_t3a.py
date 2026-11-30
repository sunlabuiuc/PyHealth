"""Sleep staging on Sleep-EDF with frozen TFM-Tokenizer features and T3A.

Author: Yicheng Shen (NetID shen71)
Paper reproduced: Test-Time Adaptation for EEG Foundation Models: A Systematic
    Study under Real-World Distribution Shifts (Lee, Pradeepkumar and Sun,
    MLHC 2026), https://arxiv.org/abs/2604.16926
Result reproduced: Table 11, T3A on the TFM-Tokenizer for sleep staging on
    Sleep-EDF-78, reported as the change from No-TTA (T3A minus No-TTA).

Pipeline:
    1. Data. ``SleepEDFDataset`` (cassette, 78 subjects, 153 nights) and a
       five-class task defined below (see its docstring for why it is not
       pyhealth.tasks.SleepStagingSleepEDF): 30-second epochs of EEG Fpz-Cz and
       Pz-Oz at 100 Hz, labels W, N1, N2, N3 (stages 3 and 4 merged) and REM,
       wake kept within 30 minutes of sleep, each channel of each epoch
       divided by its 95th percentile of absolute amplitude.
    2. Features. The authors' pretrained TFM-Tokenizer, frozen, built with
       PyHealth's own ``get_tfm_tokenizer_2x2x8`` (see ``load_tokenizer``).
       The weights come from the authors' Hugging Face repo
       ``Jathurshan/TFM-Tokenizer``, which the README of
       https://github.com/Jathurshan0330/TFM-Tokenizer links to. Each epoch
       becomes 64 numbers: the token embeddings averaged over both channels
       and all time frames.
    3. Split by subject, seed 0: 16 test, 8 validation, 54 training subjects.
    4. No-TTA. ``pyhealth.models.T3A`` trained with adaptation off (AdamW,
       learning rate 1e-3, weight decay 1e-4, batch 512, 10 passes, best
       validation kappa), five seeds.
    5. T3A. The same models with adaptation on, the 16 test subjects streamed
       once in subject order, batch 64, no reset between subjects (the
       paper's setting, filter_k 20).
    6. Ablation (new, not in the paper): T3A's filter size, filter_k in
       5, 20, 50, 100 and all (-1). The paper fixes it at 20 and varies only
       the batch size.

Findings (reference run on Google Colab with a T4 GPU, PyHealth 2.0.0; the
    model code was checked to give the same logits as that run's T3A, and this
    script runs the same steps). Test set: 16 subjects, 39,259 epochs. Mean
    +- SD over five seeds; changes are T3A minus No-TTA.

    =====================  ===============  ===============  ===============
    setting                bacc             kappa            weighted F1
    =====================  ===============  ===============  ===============
    No-TTA                 0.574 +- 0.005   0.567 +- 0.001   0.667 +- 0.003
    T3A, filter_k 20       0.554            0.424            0.587
    change, ours           -0.019 +- 0.012  -0.142 +- 0.012  -0.081 +- 0.008
    change, paper Tab. 11  -0.014 +- 0.007  -0.130 +- 0.020  -0.076 +- 0.017
    change, filter_k 5     -0.023 +- 0.014  -0.141 +- 0.019  -0.079 +- 0.014
    change, filter_k 50    -0.013 +- 0.011  -0.138 +- 0.011  -0.077 +- 0.007
    change, filter_k 100   -0.012 +- 0.010  -0.134 +- 0.008  -0.074 +- 0.005
    change, keep all       +0.031 +- 0.006  -0.064 +- 0.006  -0.033 +- 0.005
    =====================  ===============  ===============  ===============

    - The reproduction holds: T3A lowers all three scores, in the same
      direction and close in size to the paper's Table 11.
    - Why it hurts here: T3A over-predicts N1. For seed 0, the test set has
      4,640 N1 epochs; No-TTA predicts 1,237 and T3A predicts 10,837, mostly
      taken from W and N2. Losing agreement on the two largest classes costs
      kappa most; balanced accuracy suffers less because it rewards N1
      recall.
    - Ablation: from filter_k 5 to 100 the losses shrink slightly. Keeping
      every support (no filter) is the only setting that raises balanced
      accuracy (+0.031) and it halves the kappa loss. The entropy filter,
      meant to keep only reliable pseudo-labels, does not help on this shift.
    - Limits: the SD covers model seeds only, on one fixed subject split; and
      T3A's memory carries over between test subjects, so the result can
      depend on their order.

Usage:
    pip install pyhealth xlrd huggingface_hub
    # Sleep-EDF Expanded from PhysioNet: SC-subjects.xls and sleep-cassette/
    python examples/sleepedf_sleep_staging_t3a.py --root /path/to/sleepedf
    # A quick run on random features, to check the script end to end:
    python examples/sleepedf_sleep_staging_t3a.py --synthetic
"""

import argparse
import json
import os
import time
from typing import ClassVar

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score

from pyhealth.datasets import create_sample_dataset
from pyhealth.models import T3A
from pyhealth.tasks import BaseTask

N_CLASSES = 5
CLASS_NAMES = ["W", "N1", "N2", "N3", "REM"]
FILTER_SIZES = [5, 20, 50, 100, -1]


# 1. Data ------------------------------------------------------------------


class SleepStagingSleepEDF5(BaseTask):
    """Five-stage sleep staging on Sleep-EDF (cassette) from two EEG channels.

    One sample is one 30-second epoch of Fpz-Cz and Pz-Oz at 100 Hz, shape
    (2, 3000). Labels: W=0, N1=1, N2=2, N3=3 (stages 3 and 4 merged), REM=4.
    Wake is kept only within ``wake_margin_min`` minutes of the first and the
    last sleep epoch of each night. Each channel of each epoch is divided by
    its 95th percentile of absolute amplitude.

    Why not ``pyhealth.tasks.SleepStagingSleepEDF``: that task covers the same
    dataset and 30-second epochs, but this reproduction needs four things it
    does not do: two named EEG channels (Fpz-Cz, Pz-Oz), stages 3 and 4 merged
    into N3 (five AASM classes), wake trimmed to 30 minutes around sleep, and
    per-channel, per-epoch percentile scaling of the TFM-Tokenizer input. The
    first three are the common Sleep-EDF-78 staging protocol. The task stays
    in this example because only this reproduction uses it.

    Args:
        wake_margin_min: minutes of wake kept before and after sleep.
        epoch_sec: epoch length in seconds.
    """

    task_name = "SleepStaging5"
    input_schema: ClassVar[dict] = {"signal": "tensor"}
    output_schema: ClassVar[dict] = {"label": "multiclass"}

    channels: ClassVar[list] = ["EEG Fpz-Cz", "EEG Pz-Oz"]
    stage_to_label: ClassVar[dict] = {
        "Sleep stage W": 0,
        "Sleep stage 1": 1,
        "Sleep stage 2": 2,
        "Sleep stage 3": 3,
        "Sleep stage 4": 3,
        "Sleep stage R": 4,
    }

    def __init__(self, wake_margin_min: float = 30.0, epoch_sec: float = 30.0):
        self.wake_margin_min = wake_margin_min
        self.epoch_sec = epoch_sec
        super().__init__()

    def __call__(self, patient) -> list[dict]:
        """Turns every night of a patient into labeled 30-second epochs."""
        import mne

        samples = []
        for night in patient.get_events():
            raw = mne.io.read_raw_edf(
                night.signal_file, include=self.channels, preload=True, verbose="error"
            )
            raw.pick(self.channels)  # fixed channel order
            raw.set_annotations(
                mne.read_annotations(night.label_file), emit_warning=False
            )
            data = raw.get_data().astype(np.float32)
            sfreq = raw.info["sfreq"]
            n = round(self.epoch_sec * sfreq)

            # One (start time, label) pair per 30-second epoch of a scored
            # stage; "Sleep stage ?" and "Movement time" are skipped.
            starts, labels = [], []
            for a in raw.annotations:
                if a["description"] not in self.stage_to_label:
                    continue
                for k in range(int(a["duration"] // self.epoch_sec)):
                    starts.append(a["onset"] + k * self.epoch_sec)
                    labels.append(self.stage_to_label[a["description"]])
            starts, labels = np.array(starts), np.array(labels)
            asleep = labels != 0
            if not asleep.any():
                continue

            margin = self.wake_margin_min * 60  # keep wake only near sleep
            keep = (starts >= starts[asleep].min() - margin) & (
                starts <= starts[asleep].max() + margin
            )
            for t, y in zip(starts[keep], labels[keep]):
                i = round(t * sfreq)
                if i + n > data.shape[1]:
                    continue
                x = data[:, i : i + n]
                scale = np.percentile(np.abs(x), 95, axis=1, keepdims=True)
                samples.append(
                    {
                        "patient_id": patient.patient_id,
                        "record_id": f"{patient.patient_id}-{night.night}",
                        "signal": x / (scale + 1e-8),
                        "label": int(y),
                    }
                )
        return samples


# 2. Features --------------------------------------------------------------


def load_tokenizer(device: str) -> torch.nn.Module:
    """The authors' pretrained TFM-Tokenizer, frozen, in eval mode.

    The example reuses the library's TFM-Tokenizer factory on purpose. The
    paper's No-TTA baseline is a classifier on TFM-Tokenizer features, and
    the authors' checkpoint loads into PyHealth's implementation with no
    missing or unexpected keys (checked below). Reusing it keeps the
    features identical to those of ``pyhealth.models.TFMTokenizer``
    instead of copying the architecture into this script. The example only
    calls the factory and never changes the TFM-Tokenizer code.

    Weights: ``pretrained/tfm_tokenizer_last.pth`` in the authors' Hugging
    Face repo ``Jathurshan/TFM-Tokenizer``, linked from the README of
    https://github.com/Jathurshan0330/TFM-Tokenizer (the source the rest of
    the repository cites).
    """
    from huggingface_hub import hf_hub_download

    from pyhealth.models.tfm_tokenizer import get_tfm_tokenizer_2x2x8

    path = hf_hub_download(
        repo_id="Jathurshan/TFM-Tokenizer",
        filename="pretrained/tfm_tokenizer_last.pth",
    )
    tokenizer = get_tfm_tokenizer_2x2x8(code_book_size=8192, emb_size=64)
    result = tokenizer.load_state_dict(torch.load(path, map_location="cpu"))
    assert not result.missing_keys and not result.unexpected_keys
    tokenizer = tokenizer.to(device).eval()
    for p in tokenizer.parameters():
        p.requires_grad_(False)
    return tokenizer


def stft_magnitude(x: torch.Tensor) -> torch.Tensor:
    """(N, 3000) at 100 Hz to (N, 100, 29): 2-second Hann windows, 1-second hop."""
    spec = torch.stft(
        x,
        n_fft=200,
        hop_length=100,
        window=torch.hann_window(200, device=x.device),
        center=False,
        onesided=True,
        return_complex=True,
    )
    return spec.abs()[:, :100, :]


@torch.no_grad()
def tfm_features(tokenizer, signals: torch.Tensor, device: str) -> torch.Tensor:
    """(B, 2, 3000) to (B, 64): token embeddings averaged over channels and
    time frames."""
    b, c, t = signals.shape
    x = signals.reshape(b * c, t).to(device)  # one row per channel
    quant_out, _, _ = tokenizer.tokenize(stft_magnitude(x), x)
    return quant_out.reshape(b, c, -1, 64).mean(dim=(1, 2)).cpu()


def extract_features(root: str, cache: str, device: str) -> dict:
    """Runs the task and the frozen tokenizer over all subjects, once.

    Returns a dict with ``x`` (epochs, 64), ``y`` and ``subject``; it is saved
    to ``cache`` and read from there on later runs.
    """
    if os.path.exists(cache):
        return torch.load(cache)
    from pyhealth.datasets import SleepEDFDataset

    dataset = SleepEDFDataset(root=root)
    task = SleepStagingSleepEDF5()
    tokenizer = load_tokenizer(device)
    feats, ys, subjects = [], [], []
    t0 = time.time()
    for j, pid in enumerate(sorted(dataset.unique_patient_ids, key=int)):
        samples = task(dataset.get_patient(pid))
        if not samples:
            continue
        x = torch.tensor(np.stack([s["signal"] for s in samples]))
        feats += [
            tfm_features(tokenizer, x[i : i + 512], device)
            for i in range(0, len(x), 512)
        ]
        ys += [s["label"] for s in samples]
        subjects += [int(pid)] * len(samples)
        if j % 10 == 0:
            print(f"{j:2d} subjects, {len(ys)} epochs, {time.time() - t0:.0f}s")
    data = {
        "x": torch.cat(feats),
        "y": torch.tensor(ys),
        "subject": torch.tensor(subjects),
    }
    torch.save(data, cache)
    return data


def synthetic_features(n_subjects: int = 30, per_subject: int = 200) -> dict:
    """Random 64-number features with a class signal and a per-subject shift."""
    g = torch.Generator().manual_seed(0)
    class_means = torch.randn(N_CLASSES, 64, generator=g)
    xs, ys, subjects = [], [], []
    for s in range(n_subjects):
        y = torch.randint(0, N_CLASSES, (per_subject,), generator=g)
        shift = 0.5 * torch.randn(64, generator=g)
        noise = torch.randn(per_subject, 64, generator=g)
        xs.append(class_means[y] + shift + 1.5 * noise)
        ys.append(y)
        subjects.append(torch.full((per_subject,), s))
    return {"x": torch.cat(xs), "y": torch.cat(ys), "subject": torch.cat(subjects)}


# 3. Split -----------------------------------------------------------------


def split_by_subject(subject: torch.Tensor, seed: int = 0) -> dict:
    """Boolean masks for test, validation and training subjects.

    16, 8 and 54 subjects for Sleep-EDF-78; the same proportions otherwise.
    """
    subjects = np.array(sorted(set(subject.tolist())))
    perm = np.random.default_rng(seed).permutation(subjects)
    n_test = round(len(perm) * 16 / 78)
    n_val = round(len(perm) * 8 / 78)
    groups = {
        "test": perm[:n_test],
        "val": perm[n_test : n_test + n_val],
        "train": perm[n_test + n_val :],
    }
    return {k: torch.isin(subject, torch.tensor(v)) for k, v in groups.items()}


# 4 to 6. Train, adapt, score ----------------------------------------------


def schema_dataset(width: int):
    """A five-sample dataset that tells the model its input width and classes.

    The features are precomputed tensors, so training reads them directly;
    the model only needs the dataset's schema and label processor.
    """
    samples = [
        {"patient_id": f"schema-{k}", "features": [0.0] * width, "label": k}
        for k in range(N_CLASSES)
    ]
    dataset = create_sample_dataset(
        samples=samples,
        input_schema={"features": "tensor"},
        output_schema={"label": "multiclass"},
        dataset_name="sleepedf",
        task_name="SleepStaging5",
    )
    vocab = dataset.output_processors["label"].label_vocab
    assert vocab == {k: k for k in range(N_CLASSES)}, vocab
    return dataset


def scores(y_true, y_pred) -> dict:
    return {
        "bacc": balanced_accuracy_score(y_true, y_pred),
        "kappa": cohen_kappa_score(y_true, y_pred),
        "wf1": f1_score(y_true, y_pred, average="weighted"),
    }


def train_model(seed, schema, data, split, device, epochs=10, batch_size=512):
    """Trains T3A with adaptation off; keeps the pass with the best
    validation kappa."""
    torch.manual_seed(seed)
    model = T3A(dataset=schema, hidden_dim=128, dropout=0.1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    x_tr = data["x"][split["train"]].to(device)
    y_tr = data["y"][split["train"]].to(device)
    x_va, y_va = data["x"][split["val"]].to(device), data["y"][split["val"]]
    g = torch.Generator().manual_seed(seed)
    best_kappa, best_state = -1.0, None
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(x_tr), generator=g).to(device)
        for i in range(0, len(x_tr), batch_size):
            idx = order[i : i + batch_size]
            loss = model(features=x_tr[idx], label=y_tr[idx])["loss"]
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(features=x_va)["logit"].argmax(1).cpu()
        kappa = cohen_kappa_score(y_va, pred)
        if kappa > best_kappa:
            best_kappa = kappa
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model.eval(), best_kappa


@torch.no_grad()
def predict(model, x, device, filter_k=None, batch_size=64) -> torch.Tensor:
    """Predicted classes. ``filter_k=None`` is No-TTA; otherwise T3A streams
    ``x`` once in order, with a fresh memory and no reset in between."""
    model.eval()
    if filter_k is None:
        model.disable_adaptation()
    else:
        model.filter_k = filter_k
        model.enable_adaptation()
    preds = [
        model(features=x[i : i + batch_size].to(device))["logit"].argmax(1).cpu()
        for i in range(0, len(x), batch_size)
    ]
    model.disable_adaptation()
    return torch.cat(preds)


def summarize(changes: list[dict]) -> str:
    return "  ".join(
        f"{k} {np.mean([c[k] for c in changes]):+.3f} "
        f"+- {np.std([c[k] for c in changes]):.3f}"
        for k in ["bacc", "kappa", "wf1"]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", help="Sleep-EDF folder (SC-subjects.xls, ...)")
    parser.add_argument("--out", default="t3a_sleepedf_output")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    if args.synthetic:
        data = synthetic_features()
    elif args.root:
        cache = os.path.join(args.out, "tfm_features_sleepedf78.pt")
        data = extract_features(args.root, cache, device)
    else:
        parser.error("give --root, or --synthetic for a quick check")
    split = split_by_subject(data["subject"])
    x_te, y_te = data["x"][split["test"]], data["y"][split["test"]]
    print(
        f"{len(data['y'])} epochs; test {int(split['test'].sum())}, "
        f"val {int(split['val'].sum())}, train {int(split['train'].sum())}"
    )
    schema = schema_dataset(data["x"].shape[1])

    models, no_tta = [], []
    for seed in range(args.seeds):
        model, val_kappa = train_model(seed, schema, data, split, device)
        m = scores(y_te, predict(model, x_te, device))
        models.append(model)
        no_tta.append(m)
        print(
            f"seed {seed}: val kappa {val_kappa:.3f} | No-TTA "
            + str({k: round(v, 3) for k, v in m.items()})
        )

    ablation = {}
    for fk in FILTER_SIZES:
        changes = []
        for seed, model in enumerate(models):
            m = scores(y_te, predict(model, x_te, device, filter_k=fk))
            changes.append({k: m[k] - no_tta[seed][k] for k in m})
        ablation["all" if fk == -1 else str(fk)] = changes
        name = "all" if fk == -1 else str(fk)
        print(f"T3A filter_k {name:>4}, change vs No-TTA: {summarize(changes)}")

    counts = {
        "true": np.bincount(y_te.numpy(), minlength=N_CLASSES).tolist(),
        "no_tta": np.bincount(
            predict(models[0], x_te, device).numpy(), minlength=N_CLASSES
        ).tolist(),
        "t3a_k20": np.bincount(
            predict(models[0], x_te, device, filter_k=20).numpy(),
            minlength=N_CLASSES,
        ).tolist(),
    }
    print("predicted classes, seed 0,", CLASS_NAMES, counts)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(
            {"no_tta": no_tta, "change": ablation, "class_counts": counts},
            f,
            indent=1,
            default=float,
        )


if __name__ == "__main__":
    main()
