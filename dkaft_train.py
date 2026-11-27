"""Training helpers mirroring the original pml_los.py and run_exp_gp_los_metric.py (plain PyTorch,
no Ignite/MLflow)."""
import copy
import inspect

import numpy as np
import torch


# --------------------------------------------------------------------------- #
# Stage 1 (optional): deep metric learning pre-training  (pml_los.run_metric_learning)
# --------------------------------------------------------------------------- #
def make_bins(model, train_dl, n_bins: int = 10) -> torch.Tensor:
    """Histogram-bin the (log) target to get pseudo class labels (paper Sec. 3.3).
    NOTE: the original binning lives in data_utils (cate=True), which I haven't seen;
    this uses equal-width histogram bins and `n_bins` is a guess."""
    y = torch.cat([model.get_target(b).cpu() for b in train_dl]).numpy()
    edges = np.histogram_bin_edges(y, bins=n_bins)
    return torch.tensor(edges[1:-1], dtype=torch.float32)


def _map_at_r(calc, embs, labs) -> float:
    """MAP@R on (embs, labs). Keyword arguments, because pytorch-metric-learning >= 2.0 changed
    get_accuracy's argument order to (query, query_labels, reference, reference_labels, ...);
    positional calls then treat the embeddings as labels ("Multi-column labels require a
    label_comparison_fn")."""
    params = inspect.signature(calc.get_accuracy).parameters
    same_src = "ref_includes_query" if "ref_includes_query" in params \
        else "embeddings_come_from_same_source"
    acc = calc.get_accuracy(query=embs, reference=embs, query_labels=labs,
                            reference_labels=labs, **{same_src: True})
    return float(acc["mean_average_precision_at_r"])


def dml_pretrain(model, train_dl, val_dl, n_bins=10, lr=3e-4, weight_decay=1e-3,
                 epochs=200, patience=15, k="max_bin_count", label_key=None):
    """SNR-distance triplet-margin loss + semihard miner; early stop on validation MAP@R.
    Like the original (ignite EarlyStopping), the LAST epoch's weights are kept, not the best."""
    from pytorch_metric_learning import distances, losses, miners, reducers
    from pytorch_metric_learning.evaluation import AccuracyCalculator

    dist = distances.SNRDistance()
    loss_fn = losses.TripletMarginLoss(margin=0.2, distance=dist, reducer=reducers.MeanReducer())
    miner = miners.TripletMarginMiner(margin=0.2, distance=dist, type_of_triplets="semihard")
    calc = AccuracyCalculator(include=("mean_average_precision_at_r",), k=k)

    if label_key is not None:   # precomputed class labels (original: the 4th element of *_c.data)
        get_labels = lambda b: b[label_key].to(model.device).long().view(-1)
    else:                       # fallback: histogram-bin the target
        edges = make_bins(model, train_dl, n_bins).to(model.device)
        get_labels = lambda b: torch.bucketize(model.get_target(b), edges)
    opt = torch.optim.Adam(model.feature_parameters(), lr=lr, weight_decay=weight_decay)
    best, bad = -float("inf"), 0

    for epoch in range(epochs):
        model.train()
        for batch in train_dl:
            labels = get_labels(batch)
            emb = model.encode(**batch)
            loss = loss_fn(emb, labels, miner(emb, labels))
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            embs = torch.cat([model.encode(**b) for b in val_dl])
            labs = torch.cat([get_labels(b) for b in val_dl])
            embs = torch.nn.functional.normalize(embs, dim=1).cpu().numpy()
            labs = labs.cpu().numpy()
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
# Stage 2: SVGP training  (run_exp_gp_los_metric.run)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(model, dl) -> dict:
    """Original metrics: MSE/R2 of the GP mean on the (log) target, plus MAD in original scale."""
    model.eval()
    mu, y, z = [], [], []
    for batch in dl:
        out = model(**batch)
        mu.append(out["logit"]); y.append(model.get_target(batch)); z.append(out["y_true"])
    mu, y, z = (torch.cat(a).cpu().numpy() for a in (mu, y, z))
    mse = float(np.mean((y - mu) ** 2))
    pred_time = np.exp(mu) if model.log_target else mu
    return {
        "mse": mse,
        "rmse": mse ** 0.5,
        "r2": float(1 - np.sum((y - mu) ** 2) / np.sum((y - y.mean()) ** 2)),
        "mad": float(np.median(np.abs(z - pred_time))),
    }


def fit(model, train_dl, val_dl, lr=3e-4, weight_decay=1e-2, gp_lr=1e-2,
        epochs=400, patience=30, start_save_epoch=50):
    """Adam with the original parameter groups: extractor (lr, weight decay), GP + likelihood
    (lr=0.01, no decay). Early stopping on validation MSE; best checkpoint is only recorded
    after `start_save_epoch` (as CheckPointAfter does) and reloaded at the end."""
    gp_params = model.gp_parameters()
    opt = torch.optim.Adam(
        [
            {"params": model.feature_parameters(), "weight_decay": weight_decay, "lr": lr},
            {"params": gp_params},
        ],
        lr=gp_lr,
    )
    best_mse, best_state, bad = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for batch in train_dl:
            opt.zero_grad()
            loss = model(**batch)["loss"]
            loss.backward()
            opt.step()
            losses.append(loss.item())
        val = evaluate(model, val_dl)

        if epoch > start_save_epoch and val["mse"] < best_mse:
            best_state = copy.deepcopy(model.state_dict())
        if val["mse"] < best_mse:
            best_mse, bad = val["mse"], 0
        else:
            bad += 1
        if epoch % 10 == 0 or bad >= patience:
            print(f"epoch {epoch:03d} train -ELBO={np.mean(losses):.3f} val={val}")
        if bad >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def make_split_indices(n: int, fold: int = 0, test_ratio: float = 0.1):
    """Same splits as data_utils.do_train_valid_test_split(cross=False): fixed 10% test
    (random_state=42); validation = 10% of the rest with random_state=fold (0..4)."""
    from sklearn.model_selection import train_test_split

    train_idx, test_idx = train_test_split(np.arange(n), test_size=test_ratio, random_state=42)
    train, valid = train_test_split(train_idx, test_size=test_ratio, random_state=fold)
    return train, valid, test_idx


def train_dkaft(model, train_dl, val_dl, use_dml: bool = True, num_batches: int = 4,
                num_train=None, dml_kwargs=None, fit_kwargs=None):
    """Full pipeline: [optional DML pre-training] -> init inducing points -> SVGP training.
    use_dml=False leaves the extractor randomly initialised when the inducing points are drawn
    (the original run_exp_gp_los variant without metric learning)."""
    if use_dml:
        dml_pretrain(model, train_dl, val_dl, **(dml_kwargs or {}))
    model.init_gp(train_dl, num_batches=num_batches, num_train=num_train)
    return fit(model, train_dl, val_dl, **(fit_kwargs or {}))
