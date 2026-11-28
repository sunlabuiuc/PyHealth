"""Training helpers mirroring the original pml_los.py / run_exp_gp_los_metric.py,
extended for right-censored data. GP training runs through
``pyhealth.trainer.Trainer``; ``evaluate`` adds the censoring-aware C-index."""
import inspect

import numpy as np
import torch

from pyhealth.trainer import Trainer


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def concordance_index(pred, time, event) -> float:
    """Harrell's C for right-censored data (higher ``pred`` = longer time)."""
    pred, time, event = map(np.asarray, (pred, time, event))
    num = den = 0.0
    for i in np.where(event == 1)[0]:
        comp = time > time[i]  # pairs in which sample i has the event first
        den += comp.sum()
        num += (pred[comp] > pred[i]).sum() + 0.5 * (pred[comp] == pred[i]).sum()
    return float(num / den) if den else float("nan")


@torch.no_grad()
def evaluate(model, dl) -> dict:
    """Validation / test metrics.

    ``loss`` and ``c_index`` use every sample (censored ones included). ``mse``,
    ``rmse``, ``r2`` and ``mad`` are the original uncensored-data metrics and are
    computed on samples with an observed event only (biased low under censoring).
    """
    model.eval()
    mu, y, z, ev, loss_sum, n = [], [], [], [], 0.0, 0
    for batch in dl:
        out = model(**batch)
        b = out["logit"].size(0)
        loss_sum += out["loss"].item() * b
        n += b
        mu.append(out["logit"])
        y.append(model.get_target(batch))
        z.append(out["y_true"])
        ev.append(out["event"])
    mu, y, z, ev = (torch.cat(a).cpu().numpy() for a in (mu, y, z, ev))

    obs = ev == 1
    m, yy, zz = mu[obs], y[obs], z[obs]
    mse = float(np.mean((yy - m) ** 2))
    pred_time = np.exp(m) if model.log_target else m
    return {
        "loss": loss_sum / n,
        "c_index": concordance_index(mu, y, ev),
        "mse": mse,
        "rmse": mse**0.5,
        "r2": float(1 - np.sum((yy - m) ** 2) / np.sum((yy - yy.mean()) ** 2)),
        "mad": float(np.median(np.abs(zz - pred_time))),
        "frac_observed": float(obs.mean()),
    }


# --------------------------------------------------------------------------- #
# Stage 1 (optional): deep metric learning pre-training (pml_los.run_metric_learning)
# --------------------------------------------------------------------------- #
def make_bins(model, train_dl, n_bins: int = 10) -> torch.Tensor:
    """Histogram-bin the (log) target of OBSERVED samples to get pseudo class labels.

    NOTE: the original labels are precomputed in its ``*_c.data`` files, whose
    binning I have not seen; equal-width bins and ``n_bins`` are a guess. Pass
    ``label_key`` to :func:`dml_pretrain` to use your own labels instead.
    """
    ys = []
    for b in train_dl:
        ys.append(model.get_target(b)[model.observed_mask(b)].cpu())
    edges = np.histogram_bin_edges(torch.cat(ys).numpy(), bins=n_bins)
    return torch.tensor(edges[1:-1], dtype=torch.float32)


def _map_at_r(calc, embs, labs) -> float:
    """MAP@R on (embs, labs), called by keyword because pytorch-metric-learning
    >= 2.0 changed get_accuracy's positional order."""
    params = inspect.signature(calc.get_accuracy).parameters
    same_src = (
        "ref_includes_query"
        if "ref_includes_query" in params
        else "embeddings_come_from_same_source"
    )
    acc = calc.get_accuracy(
        query=embs,
        reference=embs,
        query_labels=labs,
        reference_labels=labs,
        **{same_src: True},
    )
    return float(acc["mean_average_precision_at_r"])


def dml_pretrain(
    model,
    train_dl,
    val_dl,
    n_bins=10,
    lr=3e-4,
    weight_decay=1e-3,
    epochs=200,
    patience=15,
    k="max_bin_count",
    label_key=None,
):
    """SNR-distance triplet-margin loss + semihard miner; early stop on val MAP@R.

    Only samples with an observed event take part: a censored time is just a lower
    bound, so its bin label would be unreliable. Like the original (Ignite
    EarlyStopping), the LAST epoch's weights are kept, not the best.
    """
    from pytorch_metric_learning import distances, losses, miners, reducers
    from pytorch_metric_learning.evaluation import AccuracyCalculator

    dist = distances.SNRDistance()
    loss_fn = losses.TripletMarginLoss(
        margin=0.2, distance=dist, reducer=reducers.MeanReducer()
    )
    miner = miners.TripletMarginMiner(
        margin=0.2, distance=dist, type_of_triplets="semihard"
    )
    calc = AccuracyCalculator(include=("mean_average_precision_at_r",), k=k)

    if label_key is not None:  # precomputed class labels
        get_labels = lambda b: b[label_key].to(model.device).long().view(-1)
    else:  # fallback: histogram-bin the target
        edges = make_bins(model, train_dl, n_bins).to(model.device)
        get_labels = lambda b: torch.bucketize(model.get_target(b), edges)

    opt = torch.optim.Adam(
        model.feature_parameters(), lr=lr, weight_decay=weight_decay
    )
    best, bad = -float("inf"), 0
    for epoch in range(epochs):
        model.train()
        loss = torch.tensor(float("nan"))
        for batch in train_dl:
            keep = model.observed_mask(batch)
            if keep.sum() < 2:
                continue
            labels = get_labels(batch)[keep]
            emb = model.encode(**batch)[keep]
            loss = loss_fn(emb, labels, miner(emb, labels))
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            embs, labs = [], []
            for b in val_dl:
                keep = model.observed_mask(b)
                embs.append(model.encode(**b)[keep])
                labs.append(get_labels(b)[keep])
            embs = torch.nn.functional.normalize(torch.cat(embs), dim=1)
            embs, labs = embs.cpu().numpy(), torch.cat(labs).cpu().numpy()
        score = _map_at_r(calc, embs, labs)
        print(f"[DML] epoch {epoch} loss={loss.item():.4f} val MAP@R={score:.4f}")
        if score > best:
            best, bad = score, 0
        else:
            bad += 1
            if bad >= patience:
                break
    return model


# --------------------------------------------------------------------------- #
# Stage 2: GP training with pyhealth.trainer.Trainer
# --------------------------------------------------------------------------- #
def make_optimizer_factory(model, lr=3e-4, weight_decay=1e-2, gp_lr=1e-2):
    """Optimizer factory with the original parameter groups: extractor (lr, weight
    decay) and GP + likelihood (gp_lr, no decay).

    ``Trainer`` builds one optimizer for all parameters, so this is passed as
    ``optimizer_class`` and ignores the arguments ``Trainer`` hands it. As a
    consequence ``Trainer``'s own ``weight_decay`` / ``optimizer_params`` have no
    effect; set them here instead.
    """

    def factory(params, **kwargs):
        return torch.optim.Adam(
            [
                {
                    "params": model.feature_parameters(),
                    "lr": lr,
                    "weight_decay": weight_decay,
                },
                {"params": model.gp_parameters(), "lr": gp_lr},
            ]
        )

    return factory


def make_split_indices(n: int, fold: int = 0, test_ratio: float = 0.1):
    """Same splits as data_utils.do_train_valid_test_split(cross=False): fixed 10%
    test (random_state=42); validation = 10% of the rest, random_state=fold."""
    from sklearn.model_selection import train_test_split

    train_idx, test_idx = train_test_split(
        np.arange(n), test_size=test_ratio, random_state=42
    )
    train, valid = train_test_split(
        train_idx, test_size=test_ratio, random_state=fold
    )
    return train, valid, test_idx


def train_dkaft(
    model,
    train_dl,
    val_dl,
    use_dml: bool = True,
    num_train=None,
    dml_kwargs=None,
    lr=3e-4,
    weight_decay=1e-2,
    gp_lr=1e-2,
    epochs=400,
    patience=30,
    device=None,
    trainer_kwargs=None,
    train_kwargs=None,
):
    """Pipeline: [optional DML pre-training] -> init inducing points -> Trainer.

    ``use_dml=False`` leaves the extractor randomly initialised when the inducing
    points are drawn (the original run_exp_gp_los variant without metric learning).
    The number of inducing points is the model's ``num_inducing``.

    Early stopping monitors the validation loss (``monitor="loss"``, minimised),
    which includes censored samples. Unlike the original it has no "only keep
    checkpoints after epoch 50" rule and does not monitor validation MSE.

    Args:
        trainer_kwargs: Extra ``Trainer(...)`` arguments (e.g. ``output_path``,
            ``exp_name``). Defaults: ``metrics=[]``, ``enable_logging=False``.
        train_kwargs: Extra ``Trainer.train(...)`` arguments.

    Returns:
        The ``Trainer``; call ``evaluate(test_dl)`` for the loss, or this module's
        :func:`evaluate` for C-index / MSE / R2 / MAD.
    """
    if use_dml:
        dml_pretrain(model, train_dl, val_dl, **(dml_kwargs or {}))
    model.init_gp(train_dl, num_train=num_train)

    t_kwargs = dict(metrics=[], enable_logging=False)
    t_kwargs.update(trainer_kwargs or {})
    trainer = Trainer(model=model, device=device, **t_kwargs)
    trainer.train(
        train_dataloader=train_dl,
        val_dataloader=val_dl,
        epochs=epochs,
        optimizer_class=make_optimizer_factory(model, lr, weight_decay, gp_lr),
        monitor="loss",
        monitor_criterion="min",
        patience=patience,
        **(train_kwargs or {}),
    )
    return trainer
