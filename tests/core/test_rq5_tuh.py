"""Tiny CPU fixtures. No real EEG or downloads. Tiny fit tests use temporary checkpoints."""

import json
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

SIGNAL = Path(__file__).parents[2] / "leaderboard/research/rq5/signal"
sys.path.insert(0, str(SIGNAL))
try:
    import run_tuh
    import tuh_data
    import tuh_score
    import tuh_train
finally:
    sys.path.pop(0)


@pytest.mark.parametrize("dataset,classes,width", [("tuab", 2, 2000), ("tuev", 6, 1000)])
def test_tuh_entry(tmp_path, monkeypatch, dataset, classes, width):
    events = dataset == "tuev"
    root = tmp_path / "edf"
    checkpoint = tmp_path / "unused.pth"
    checkpoint.touch()
    names = [f"EEG {c}-REF" for c in tuh_train.TUH_REFERENTIAL_CHANNELS]
    signal = np.tile(np.arange(2100.), (23, 1))
    for part, count in (("train", 10), ("eval", 2)):
        for i in range(count):
            patient = f"{part}{i}"
            for label in (["events"] if events else ["normal", "abnormal"]):
                parent = root / part / patient if events else root / part / label / "01_tcp_ar"
                parent.mkdir(parents=True, exist_ok=True)
                (parent / f"{patient}_{label}.edf").touch()

    def event_reader(path, **params):
        rows = np.array([[0, 2, 3, c + 1] for c in range(6)])
        raw = SimpleNamespace(ch_names=names, info={"ch_names": names})
        return signal, np.arange(2100) / 200, rows, raw

    monkeypatch.setattr(tuh_data.Events, "readEDF", staticmethod(event_reader))
    monkeypatch.setattr(tuh_data.Abnormal, "read_and_process_edf",
                        staticmethod(lambda path, **params: (signal, names)))
    monkeypatch.setitem(tuh_data.RELEASE, events, (10 * classes, 2 * classes, 10, 2, 0))
    calls = []

    def fake_fit(data, spec, seed, base, lr, folder, checkpoint, device):
        x, meta, splits = data
        calls.append((id(data), seed, base, lr))
        tr, val, test = splits[seed]
        assert x.shape == (12 * classes, 23, width)
        assert len(tr) == 8 * classes and len(val) == 2 * classes
        assert not set(meta["patient_id"][tr]).intersection(meta["patient_id"][val])
        assert x[0, 0, -1] == width - 1
        folder.mkdir(parents=True)
        fields = {k: meta[k][test.numpy()] for k in ("patient_id", "window_id", "label")}
        prob = np.eye(classes)[fields["label"]]
        np.savez(folder / "test.npz", **fields, pred=prob.argmax(1), prob=prob)
        return dict(epoch=1, best=float(lr != .0003), test=tuh_score.metrics(fields["label"], prob))

    monkeypatch.setattr(run_tuh, "fit", fake_fit)
    monkeypatch.setattr(run_tuh, "score", partial(tuh_score.score, draws=4))
    out = tmp_path / "results"
    path = run_tuh.run(dataset, root, checkpoint, out, "cpu", "synthetic")
    assert path == out / dataset / run_tuh.TASKS[dataset][0] / "labram_base/result.json"
    result = json.loads(path.read_text())
    assert result["metric"] == ("cohen_kappa" if events else "auroc")
    assert result["baseline"]["learning_rate"] == .001
    assert len(calls) == 12 and len({c[0] for c in calls}) == 1
    assert result["patients"] == {"train": 8, "validation": 2, "test": 2}
    for m in result["all_metrics"].values():
        assert m["bootstrap_95"]["draws"] == 4
        assert m["bootstrap_95"]["reproduction_minus_baseline"] == [0, 0]
        assert m["reproduction"]["per_seed"] == [1] * 5
    assert "patient_id" not in path.read_text()
    with pytest.raises(FileExistsError):
        run_tuh.run(dataset, root, checkpoint, out, "cpu", "synthetic")


def test_training_inputs():
    x = torch.arange(4 * 23 * 1000, dtype=torch.float).reshape(4, 23, 1000)
    mean, sd = tuh_train.statistics(x, torch.tensor([0, 1]))
    torch.testing.assert_close(mean, x[:2].double().mean((0, 2), keepdim=True))
    torch.testing.assert_close(sd, x[:2].double().std((0, 2), keepdim=True))
    assert tuh_train.steps(x, mean, sd).shape == (4, 20, 1150)
    assert tuh_train.steps(x.repeat(1, 1, 2), mean, sd).shape == (4, 40, 1150)
    rates = tuh_train.schedule(run_tuh.load_spec("tuab")["training"], 2)
    assert len(rates) == 100 and rates[0] == 0 and rates[9] == rates[10] == .0005
    assert rates[-1] == 1e-6 and np.all(np.diff(rates[10:]) < 0)


def test_reject_overlap():
    meta = dict(patient_id=np.array(["same", "same"]), split=np.array(["train", "eval"]))
    with pytest.raises(ValueError, match="both official"):
        tuh_data.partitions(meta, [0])


def test_positive_class():
    y = np.array([0, 1, 0, 1])
    prob = np.array([[.1, .9], [.2, .8], [.8, .2], [.3, .7]])
    scores = tuh_score.metrics(y, prob)
    assert scores["auroc"] == .5
    assert scores["pr_auc"] == pytest.approx((.5 + 2 / 3) / 2)


@pytest.mark.parametrize("dataset,classes,width", [("tuab", 2, 2000), ("tuev", 6, 1000)])
@torch.no_grad()
def test_model_inputs(dataset, classes, width, monkeypatch):
    spec = run_tuh.load_spec(dataset)
    calls = []
    monkeypatch.setattr(tuh_train.LaBraM, "load_pretrained_weights",
                        lambda self, path, map_location: calls.append((path, map_location)))
    for base in (False, True):
        shape = (23, width) if base else (width // 50, 1150)
        inputs = torch.zeros(classes, *shape)
        model, params = tuh_train.make_model(inputs, spec, base, .0005, "dummy", "cpu")
        logits = model.eval()(signal=inputs[:1])["logit"]
        assert logits.shape == (1, classes) and torch.isfinite(logits).all()
        if base:
            assert model.signal_scale == 100
            assert {group["weight_decay"] for group in params} == {0., .05}
            assert max(group["lr"] for group in params) == .0005
    assert calls == [("dummy", "cpu")]


def test_missing_montage(monkeypatch):
    def missing(*args, **kwargs):
        raise ValueError("missing 23-channel referential montage")

    monkeypatch.setattr(tuh_data.Abnormal, "read_and_process_edf", staticmethod(missing))
    assert tuh_data.recording(Path("unused.edf"), False, {}) is None
    raw = SimpleNamespace(ch_names=[])
    monkeypatch.setattr(tuh_data.Events, "readEDF", staticmethod(lambda *a: (None, None, None, raw)))
    assert tuh_data.recording(Path("unused.edf"), True, {}) is None


def test_patient_draws_and_alignment(tmp_path):
    spec = run_tuh.load_spec("tuab")
    spec["controls"]["seeds"] = [0]
    labels = np.array([0, 1, 0, 1, 0, 1])
    fields = dict(patient_id=np.repeat(["A", "B", "C"], 2), window_id=np.arange(6), label=labels)
    np.savez(tmp_path / "meta.npz", split=np.repeat("eval", 6), **fields)
    np.savez(tmp_path / "split0.npz", train=[0], val=[1], test=np.arange(6))
    runs = {}
    for model in ("labram_base", "gru"):
        folder = tmp_path / model / "seed0"
        folder.mkdir(parents=True)
        pred = labels.copy()
        if model == "gru":
            pred[:2] = 1 - pred[:2]
        np.savez(folder / "test.npz", prob=np.eye(2)[pred], pred=pred, **fields)
        runs[model] = dict(seeds=[dict(epoch=1, best=.9)], lr=.001, tuning={})
    result = tuh_score.score(spec, tmp_path, runs, "synthetic", draws=10)
    assert result["gap_to_baseline"] == pytest.approx(1 / 3, abs=1e-6)
    with np.load(tmp_path / "bootstrap.npz") as data:
        draws = np.random.default_rng(0).integers(3, size=(10, 3))
        np.testing.assert_array_equal(data["draws"], draws)
        np.testing.assert_allclose(data["dist"][:, 1, 0], (draws != 0).mean(1))
    fields["window_id"] = fields["window_id"][::-1]
    np.savez(folder / "test.npz", prob=np.eye(2)[pred], pred=pred, **fields)
    with pytest.raises(AssertionError):
        tuh_score.score(spec, tmp_path, runs, "synthetic", draws=1)


@pytest.mark.parametrize("failure", ["prepare", "gru", "labram_base"])
def test_failure_stops_before_next_model(tmp_path, monkeypatch, failure):
    root = tmp_path / "input"
    for part in ("train", "eval"):
        (root / part).mkdir(parents=True)
    checkpoint = tmp_path / "unused.pth"
    checkpoint.touch()
    calls = []

    def prepare(*args):
        calls.append("prepare")
        if failure == "prepare":
            raise ValueError("synthetic preparation failure")
        return object()

    def evaluate(self, task, model, data, output):
        from pyhealth.benchmarks.base import Result
        calls.append(model["id"])
        if model["id"] == failure:
            raise ValueError("synthetic model failure")
        return Result("success", {}, {})

    def unexpected_score(*args):
        pytest.fail("Scoring must not run after a failed evaluation")

    monkeypatch.setattr(run_tuh, "prepare", prepare)
    monkeypatch.setattr(run_tuh.TUHBenchmark, "_evaluate_one", evaluate)
    monkeypatch.setattr(run_tuh, "score", unexpected_score)
    with pytest.raises((ValueError, RuntimeError), match="synthetic"):
        run_tuh.run("tuab", root, checkpoint, tmp_path / "out", "cpu", "synthetic")
    expected = ["prepare"] if failure == "prepare" else ["prepare", "gru"]
    if failure == "labram_base":
        expected.append("labram_base")
    assert calls == expected
    assert not (tmp_path / "out/tuab/abnormality_detection/labram_base/result.json").exists()


@pytest.mark.parametrize("status", ["", " M tracked.py\n", "?? untracked.py\n"])
def test_checkout_revision(monkeypatch, status):
    calls = []

    def git(args, **kwargs):
        calls.append(args)
        return status if args[1] == "status" else "synthetic-revision\n"

    monkeypatch.setattr(run_tuh.subprocess, "check_output", git)
    if status:
        with pytest.raises(RuntimeError, match="clean checkout"):
            run_tuh.checkout_revision()
        assert len(calls) == 1
    else:
        assert run_tuh.checkout_revision() == "synthetic-revision"
        assert calls[-1] == ["git", "rev-parse", "HEAD"]
    assert calls[0] == ["git", "status", "--porcelain", "--untracked-files=all"]


def test_dirty_cli_stops_before_run(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_tuh.py", "tuab", "--data-root", "synthetic",
                                    "--checkpoint", "unused", "--output-dir", "unused"])
    monkeypatch.setattr(run_tuh.subprocess, "check_output", lambda *a, **k: "?? changed\n")
    monkeypatch.setattr(run_tuh, "run", lambda **k: pytest.fail("Dirty CLI reached run"))
    with pytest.raises(RuntimeError, match="clean checkout"):
        run_tuh.main()


@pytest.mark.parametrize("dataset,base,classes", [("tuab", False, 2), ("tuev", True, 6)])
def test_real_fit_tiny_cpu(tmp_path, monkeypatch, dataset, base, classes):
    """Keep fit, loss, backward, AdamW, checkpoint IO and prediction IO real."""
    spec = run_tuh.load_spec(dataset)
    cfg = spec["training"] if base else spec["baseline"]["training"]
    cfg.update(batch_size=2, learning_rate=.01, warmup_epochs=0, epochs=2,
               min_lr=.005, accumulation=2, max_epochs=3, patience=1)
    ntrain = classes * 2 + 1
    nval, ntest = classes * 2, classes
    count = ntrain + nval + ntest
    generator = torch.Generator().manual_seed(123)
    x = torch.randn(count, 2, 100, generator=generator)
    y = np.r_[np.arange(ntrain) % classes, np.arange(nval) % classes, np.arange(ntest)]
    meta = dict(label=y, patient_id=np.array([f"synthetic{i}" for i in range(count)]),
                window_id=np.arange(count))
    train = torch.arange(ntrain)
    val = torch.arange(ntrain, ntrain + nval)
    test = torch.arange(ntrain + nval, count)
    captured = {}

    class Tiny(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.linear = torch.nn.Linear(width, classes)

        def forward(self, signal):
            return {"logit": self.linear(signal.flatten(1))}

    def make_model(examples, spec, is_base, lr, checkpoint, device):
        assert is_base == base and device == "cpu"
        model = Tiny(examples[0].numel()).to(device)
        captured["model"] = model
        captured["initial"] = {k: v.clone() for k, v in model.state_dict().items()}
        return model, model.parameters()

    optimizer_step = torch.optim.AdamW.step
    snapshots = []

    def step(opt, *args, **kwargs):
        value = optimizer_step(opt, *args, **kwargs)
        snapshots.append({k: v.detach().clone() for k, v in captured["model"].state_dict().items()})
        return value

    original_metrics = tuh_train.metrics

    def metrics(labels, prob):
        result = original_metrics(labels, prob)
        if len(labels) == nval:
            result[cfg["monitor"]] = .5  # tied validation scores select earliest epoch
        return result

    monkeypatch.setattr(tuh_train, "make_model", make_model)
    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    monkeypatch.setattr(tuh_train, "metrics", metrics)
    folder = tmp_path / "synthetic-fit"
    result = tuh_train.fit((x, meta, [(train, val, test)]), spec, 0, base, .01,
                           folder, None, "cpu")
    history = json.loads((folder / "history.json").read_text())
    assert len(history) == 2  # GRU max_epochs=3 stops on the first tied epoch
    assert result["epoch"] == 1 and result["best"] == .5
    updates = ntrain // 4 if base else (ntrain + 1) // 2
    assert len(snapshots) == 2 * updates
    initial = captured["initial"]
    assert any(not torch.equal(initial[k], snapshots[0][k]) for k in initial)
    best = torch.load(folder / "best.pt", weights_only=True, map_location="cpu")
    for key in best:
        torch.testing.assert_close(best[key], snapshots[updates - 1][key], rtol=0, atol=0)
        torch.testing.assert_close(captured["model"].state_dict()[key], best[key], rtol=0, atol=0)
    assert any(not torch.equal(best[k], snapshots[-1][k]) for k in best)
    for epoch in (1, 2):
        with np.load(folder / f"epoch{epoch}.npz") as record:
            order = record["order"]
            assert len(order) == (updates * 4 if base else ntrain)
            assert len(np.unique(order)) == len(order) and set(order) <= set(train.tolist())
            assert len(record["loss"]) == updates * (2 if base else 1)
            assert len(record["lr"]) == updates
            assert np.isfinite(record["loss"]).all()
    if base:
        features = x[test]
        assert not (folder / "stats.npz").exists()
    else:
        with np.load(folder / "stats.npz") as stats:
            torch.testing.assert_close(torch.from_numpy(stats["mean"]), x[train].double().mean((0, 2), keepdim=True))
            features = tuh_train.steps(x[test], torch.from_numpy(stats["mean"]), torch.from_numpy(stats["sd"]))
    with torch.no_grad():
        expected = captured["model"].eval()(signal=features)["logit"].softmax(1).numpy()
    with np.load(folder / "test.npz") as output:
        np.testing.assert_allclose(output["prob"], expected, rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(output["pred"], expected.argmax(1))
        for key in ("label", "patient_id", "window_id"):
            np.testing.assert_array_equal(output[key], meta[key][test.numpy()])
        assert result["test"] == original_metrics(output["label"], output["prob"])
