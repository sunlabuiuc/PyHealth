"""Synthetic copy-memory experiments of Oh et al. (2019) with MixLSTMLayer.

Contributors: Taz Vongpatarakul (NetID: nv21), Gus Suksathien (NetID: ys60)
Paper: Oh et al. (2019), "Relaxed Parameter Sharing: Effectively Modeling
    Time-Varying Relationships in Clinical Time-Series", MLHC 2019,
    https://proceedings.mlr.press/v106/oh19a.html

The paper's synthetic task controls the amount of temporal conditional shift.
Each sequence has T = 30 steps of d = 3 inputs, 90% of them 0 and the rest
uniform in [0, 100]. From step l = 10 on, the target is a weighted sum of the
previous l inputs:

    y_t = sum_{j=1..l} k_t[j] * sum_c d_t[c] * x_{t-l+j-1, c}

The weights over lags (k_t) and over input dimensions (d_t) are random at
t = l and then drift: ``k_t = normalize(k_{t-1} + U(-delta, delta))`` (same
for d_t), where ``normalize`` min-max scales and then divides by the sum, as
in the authors' generator. ``delta = 0`` means the same relationship at every
step; larger deltas mean more shift. Models are scored by the test MSE over
steps t >= l (in the original units of y).

The generator is our own implementation of the procedure described in the
paper (Sec. 4.1) and in the authors' data generator; the models are
:class:`~pyhealth.models.MixLSTMLayer` with a :class:`~pyhealth.models.MixedLinear`
output layer, so LSTM, shiftLSTM and mixLSTM share one implementation.

Experiments (``--experiments``):

    delta      Test MSE vs. delta in {0, 0.1, 0.2, 0.3, 0.4} for LSTM, the
               paper's synthetic baseline "LSTM (2 layers)" (torch.nn.LSTM with
               an additional layer), shiftLSTM-30 (new parameters at every
               step), mixLSTM-2 and, as an extension, mixLSTM-2 with a 10x
               faster-learning mixing table (``mixing_scale=10``), over
               ``--draws`` random weight trajectories per delta (paper Fig. 2a:
               25 tasks = 5 deltas x 5 draws).
    size       Test MSE vs. training-set size at delta = 0.3 (paper Fig. 2b).
    k          Test MSE vs. the number of cells K at delta = 0.3 for shiftLSTM
               and mixLSTM (paper Fig. 3).

Expected (paper): with 1,000 training sequences the LSTM's error grows with
delta; mixLSTM-2 stays low at every delta with about 15x fewer parameters
than shiftLSTM-30; and the LSTM catches up as the training set grows.

Our results (defaults: 5 trajectories, hidden size 100): the LSTM's test MSE
grows with delta (5.5 at delta = 0, 13.7 at 0.3, 16.0 at 0.4), and
shiftLSTM-30 stays below 2 at every delta. mixLSTM-2 improves on the LSTM only
from delta = 0.3 (12.5 at 0.3), because its mixing coefficients barely move in
the 300 optimizer steps of this budget; with ``mixing_scale=10`` it reaches
11.1. The 2-layer LSTM behaves like the single-layer one up to 2,000
sequences (13.9 and 13.7 at delta = 0.3). With more data both catch up, as in
the paper's Fig. 2b: with 16,000 sequences the LSTM reaches 3.1 and the 2-layer
LSTM 1.0 (``--experiments size --models LSTM "LSTM (2 layers)" --sizes 4000
8000 16000``).

Training follows the authors' code: Adam (lr 1e-3), batch size 100, at most
30 epochs, stopping once the validation MSE changes by less than 5e-5 over 5
epochs, and testing the epoch with the best validation MSE.

Usage:

    python examples/synthetic_copy_memory_mixlstm.py --experiments delta size k
    python examples/synthetic_copy_memory_mixlstm.py --hidden-dims 100 300 700

The paper searched hidden sizes in {100, ..., 1100} with 40 random restarts;
by default this script uses one hidden size (100) and 5 weight draws, and the
three default experiments take a little over an hour on a 2-core CPU. Results
are written to ``--output-dir`` as JSON, a Markdown table and a plot.
"""

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pyhealth.models import MixedLinear, MixLSTMLayer

SCALE = 100.0  # inputs and targets are divided by this for training


def _normalize(values: np.ndarray) -> np.ndarray:
    """Min-max scales a vector, then makes it sum to 1 (authors' convention)."""
    shifted = values - values.min()
    span = shifted.max()
    if span <= 0:  # constant vector: uniform weights
        return np.full_like(values, 1.0 / len(values))
    shifted = shifted / span
    return shifted / shifted.sum()


@dataclass
class SyntheticTask:
    """Time-varying weights of one synthetic copy-memory task."""

    lag_weights: np.ndarray  # (T, l): k_t
    dim_weights: np.ndarray  # (T, d): d_t
    lag: int
    delta: float

    @classmethod
    def draw(cls, steps: int, dims: int, lag: int, delta: float,
             rng: np.random.Generator) -> "SyntheticTask":
        lag_weights = np.ones((steps, lag)) / lag
        dim_weights = np.ones((steps, dims)) / dims
        lag_weights[lag] = _normalize(rng.uniform(size=lag))
        dim_weights[lag] = _normalize(rng.uniform(size=dims))
        for t in range(lag + 1, steps):
            lag_weights[t] = _normalize(
                lag_weights[t - 1] + rng.uniform(-delta, delta, size=lag)
            )
            dim_weights[t] = _normalize(
                dim_weights[t - 1] + rng.uniform(-delta, delta, size=dims)
            )
        return cls(lag_weights, dim_weights, lag, delta)

    def sample(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """``n`` sequences: inputs ``(n, T, d)`` and targets ``(n, T)``."""
        steps, dims = self.lag_weights.shape[0], self.dim_weights.shape[1]
        x = np.zeros(n * steps * dims)
        nonzero = rng.choice(x.size, size=x.size // 10, replace=False)
        x[nonzero] = rng.uniform(size=nonzero.size) * 100.0
        x = x.reshape(n, steps, dims)
        y = np.zeros((n, steps))
        for t in range(self.lag, steps):
            window = x[:, t - self.lag : t, :]  # (n, l, d)
            y[:, t] = (window @ self.dim_weights[t]) @ self.lag_weights[t]
        return x.astype(np.float32), y.astype(np.float32)


class SequenceRegressor(nn.Module):
    """MixLSTMLayer + MixedLinear: one prediction per step."""

    def __init__(self, input_size: int, hidden_size: int, num_cells: int,
                 mixing: str, steps: int, mixing_scale: float = 1.0) -> None:
        super().__init__()
        self.rnn = MixLSTMLayer(input_size, hidden_size, num_cells=num_cells,
                                max_len=steps, mixing=mixing,
                                mixing_scale=mixing_scale)
        self.out = MixedLinear(hidden_size, 1, num_cells=num_cells)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs, _, weights = self.rnn(x)
        return self.out(outputs, weights).squeeze(-1)


class TorchLSTMRegressor(nn.Module):
    """A stacked ``torch.nn.LSTM`` + linear layer: the paper's synthetic LSTM.

    Oh et al. (2019, Sec. 4.4) gave the synthetic LSTM an additional layer to
    make up for its lower capacity than the multi-cell models.
    """

    def __init__(self, input_size: int, hidden_size: int, layers: int) -> None:
        super().__init__()
        self.rnn = nn.LSTM(input_size, hidden_size, num_layers=layers,
                           batch_first=True)
        self.out = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs, _ = self.rnn(x)
        return self.out(outputs).squeeze(-1)


MODELS = {
    "LSTM": {"num_cells": 1, "mixing": "mix"},
    # The paper's synthetic baseline: torch.nn.LSTM with an additional layer.
    "LSTM (2 layers)": {"num_cells": 1, "mixing": "mix", "layers": 2},
    "shiftLSTM-30": {"num_cells": 30, "mixing": "shift"},
    "mixLSTM-2": {"num_cells": 2, "mixing": "mix"},
    # Extension: the mixing table learns 10x faster (MixLSTMLayer.mixing_scale).
    "mixLSTM-2 (mixing_scale=10)": {"num_cells": 2, "mixing": "mix",
                                    "mixing_scale": 10.0},
}


def train_model(spec: dict, data: dict, args: argparse.Namespace, seed: int,
                hidden: int) -> tuple[float, float, int, int]:
    """Trains with early stopping on validation MSE; returns val/test MSE."""
    torch.manual_seed(seed)
    if spec.get("layers"):
        model = TorchLSTMRegressor(args.dims, hidden, spec["layers"])
    else:
        model = SequenceRegressor(args.dims, hidden, spec["num_cells"],
                                  spec["mixing"], args.steps,
                                  spec.get("mixing_scale", 1.0))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    lag = args.lag

    def mse(split: str) -> float:
        model.eval()
        x, y = data[split]
        with torch.no_grad():
            pred = model(x)
        model.train()
        return float(((pred[:, lag:] - y[:, lag:]) ** 2).mean()) * SCALE**2

    x_train, y_train = data["train"]
    generator = torch.Generator().manual_seed(seed)
    best = (math.inf, None, 0)
    history: list[float] = []
    for epoch in range(args.epochs):
        order = torch.randperm(len(x_train), generator=generator)
        for start in range(0, len(order), args.batch_size):
            idx = order[start : start + args.batch_size]
            pred = model(x_train[idx])
            loss = ((pred[:, lag:] - y_train[idx][:, lag:]) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        val = mse("val")
        history.append(val)
        if val < best[0]:
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best = (val, state, epoch + 1)
        # The authors' rule: stop once the validation MSE has changed by less
        # than ``stop_tol`` over the last ``stop_window`` epochs (a plateau).
        # Stopping after a few epochs without improvement instead ends runs
        # that sit on the initial "predict the mean" plateau.
        window = args.stop_window
        if len(history) > window and abs(history[-1 - window] - val) < args.stop_tol:
            break
    model.load_state_dict(best[1])
    params = sum(p.numel() for p in model.parameters())
    return best[0], mse("test"), params, best[2]


@dataclass
class Result:
    experiment: str
    delta: float
    draw: int
    train_size: int
    model: str
    num_cells: int
    hidden: int
    val_mse: float
    test_mse: float
    parameters: int
    epochs: int
    seconds: float


def run_setting(experiment, delta, draw, train_size, models, args, results):
    rng = np.random.default_rng(1000 * draw + round(delta * 100))
    task = SyntheticTask.draw(args.steps, args.dims, args.lag, delta, rng)
    data = {}
    for split, n in (("train", train_size), ("val", args.n), ("test", args.n)):
        x, y = task.sample(n, rng)
        data[split] = (torch.from_numpy(x) / SCALE, torch.from_numpy(y) / SCALE)
    for name, spec in models.items():
        best = None
        for hidden in args.hidden_dims:
            start = time.time()
            val, test, params, epochs = train_model(spec, data, args, seed=draw,
                                                    hidden=hidden)
            candidate = Result(experiment, delta, draw, train_size, name,
                               spec["num_cells"], hidden, val, test, params, epochs,
                               time.time() - start)
            if best is None or candidate.val_mse < best.val_mse:
                best = candidate
        results.append(best)
        print(f"{experiment:6s} delta={delta:.1f} draw={draw} N={train_size:5d} "
              f"{name:14s} H={best.hidden:4d} val={best.val_mse:8.3f} "
              f"test={best.test_mse:8.3f} params={best.parameters:7d} "
              f"epochs={best.epochs:2d} {best.seconds:5.1f}s", flush=True)


def table(results, experiment, key, models) -> str:
    rows = [r for r in results if r.experiment == experiment]
    if not rows:
        return ""
    values = sorted({getattr(r, key) for r in rows})
    names = [m for m in models if any(r.model == m for r in rows)]
    lines = [f"| {key} | " + " | ".join(names) + " |",
             "|---|" + "---|" * len(names)]
    for value in values:
        cells = []
        for name in names:
            mses = [r.test_mse for r in rows if getattr(r, key) == value
                    and r.model == name]
            cells.append(f"{np.mean(mses):.2f} ± {np.std(mses):.2f}" if mses else "")
        lines.append(f"| {value:g} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot(results, path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    panels = [(e, k) for e, k in (("delta", "delta"), ("size", "train_size"),
                                  ("k", "num_cells"))
              if any(r.experiment == e for r in results)]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.6))
    axes = np.atleast_1d(axes)
    for ax, (experiment, key) in zip(axes, panels, strict=True):
        rows = [r for r in results if r.experiment == experiment]
        families = sorted({r.model.split("-")[0] if experiment == "k" else r.model
                           for r in rows})
        for family in families:
            subset = [r for r in rows
                      if (r.model.split("-")[0] if experiment == "k" else r.model)
                      == family]
            xs = sorted({getattr(r, key) for r in subset})
            means = [np.mean([r.test_mse for r in subset if getattr(r, key) == x])
                     for x in xs]
            sds = [np.std([r.test_mse for r in subset if getattr(r, key) == x])
                   for x in xs]
            ax.errorbar(xs, means, yerr=sds, marker="o", capsize=3, label=family)
        ax.set_xlabel({"delta": "delta (amount of shift)",
                       "train_size": "training sequences",
                       "num_cells": "number of cells K"}[key])
        ax.set_ylabel("test MSE")
        if key in ("train_size", "num_cells"):
            ax.set_xscale("log")
        ax.set_title(experiment)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--experiments", nargs="+", default=["delta", "size", "k"],
                        choices=["delta", "size", "k"])
    parser.add_argument("--models", nargs="+", default=list(MODELS),
                        choices=list(MODELS),
                        help="Models of the 'delta' and 'size' experiments.")
    parser.add_argument("--deltas", type=float, nargs="+",
                        default=[0.0, 0.1, 0.2, 0.3, 0.4])
    parser.add_argument("--sizes", type=int, nargs="+",
                        default=[100, 250, 500, 1000, 2000])
    parser.add_argument("--shift-k", type=int, nargs="+", default=[1, 2, 5, 10, 30])
    parser.add_argument("--mix-k", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--draws", type=int, default=5,
                        help="Random weight trajectories per setting (paper: 5).")
    parser.add_argument("--draw-ids", type=int, nargs="+", default=None,
                        help="Run only these trajectories (default: 0 .. draws-1). "
                        "Each trajectory is seeded by its id, so runs of "
                        "different ids can be merged.")
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=[100],
                        help="Hidden sizes tried per model; best on validation.")
    parser.add_argument("--n", type=int, default=1000,
                        help="Sequences per split (training size in 'delta').")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--dims", type=int, default=3)
    parser.add_argument("--lag", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--stop-window", type=int, default=5,
                        help="Early stopping: epochs compared (authors: 5).")
    parser.add_argument("--stop-tol", type=float, default=5e-5,
                        help="Early stopping: minimum change of the validation "
                        "MSE over --stop-window epochs (authors: 5e-5).")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--tag", default="synthetic_copy_memory",
                        help="Output file name stem.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    results: list[Result] = []
    models = {name: MODELS[name] for name in args.models}
    draws = args.draw_ids if args.draw_ids is not None else list(range(args.draws))
    args.draws = len(draws)
    if "delta" in args.experiments:
        for delta in args.deltas:
            for draw in draws:
                run_setting("delta", delta, draw, args.n, models, args, results)
    if "size" in args.experiments:
        for size in args.sizes:
            for draw in draws:
                run_setting("size", 0.3, draw, size, models, args, results)
    if "k" in args.experiments:
        cells = {f"shiftLSTM-{k}": {"num_cells": k, "mixing": "shift"}
                 for k in args.shift_k if k <= args.steps}
        cells.update({f"mixLSTM-{k}": {"num_cells": k, "mixing": "mix"}
                      for k in args.mix_k})
        for draw in draws:
            run_setting("k", 0.3, draw, args.n, cells, args, results)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    order = list(MODELS) + sorted({r.model for r in results} - set(MODELS))
    sections = [
        "## Synthetic copy-memory task (Oh et al., 2019, Sec. 4.1)",
        "",
        (
            f"T={args.steps}, d={args.dims}, l={args.lag}; {args.n} validation and "
            f"test sequences; {args.draws} weight draws per setting; hidden sizes "
            f"{args.hidden_dims} (best on validation); Adam lr {args.lr}, batch "
            f"{args.batch_size}, up to {args.epochs} epochs (stop when the "
            f"validation MSE changes by < {args.stop_tol:g} over "
            f"{args.stop_window} epochs; best epoch kept). Test MSE over steps "
            "t >= l, mean ± sd over draws."
        ),
    ]
    for experiment, key, title in (
        ("delta", "delta", f"### Test MSE vs. delta ({args.n} training sequences)"),
        ("size", "train_size", "### Test MSE vs. training-set size (delta = 0.3)"),
        ("k", "num_cells", "### Test MSE vs. number of cells K (delta = 0.3)"),
    ):
        rows = [r for r in results if r.experiment == experiment]
        if not rows:
            continue
        text = table_k(rows) if experiment == "k" else table(
            results, experiment, key, order
        )
        sections += ["", title, "", text]
    params = {r.model: r.parameters for r in results if r.experiment == "delta"}
    if params:
        sections += ["", "Parameters: " + ", ".join(f"{k} {v:,}"
                                                     for k, v in params.items())]
    markdown = "\n".join(sections) + "\n"
    print(markdown)
    (out / f"{args.tag}.md").write_text(markdown)
    with open(out / f"{args.tag}.json", "w") as handle:
        json.dump({"args": vars(args), "results": [asdict(r) for r in results]},
                  handle, indent=1)
    plot(results, out / f"{args.tag}.png")


def table_k(rows: list[Result]) -> str:
    lines = ["| K | shiftLSTM | mixLSTM |", "|---|---|---|"]
    for k in sorted({r.num_cells for r in rows}):
        cells = []
        for family in ("shiftLSTM", "mixLSTM"):
            mses = [r.test_mse for r in rows
                    if r.num_cells == k and r.model.startswith(family)]
            cells.append(f"{np.mean(mses):.2f} ± {np.std(mses):.2f}" if mses else "")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
