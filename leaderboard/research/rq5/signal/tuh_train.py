"""TUH fine-tuning and matched GRU. Only training indices enter normalization."""

import json
import math

import numpy as np
import torch
from torch.nn import functional as F

from examples.eeg.eeg_models.labram_tuh_finetuning import layer_decay_param_groups
from pyhealth.datasets.sample_dataset import SampleBuilder
from pyhealth.models import LaBraM, RNN
from pyhealth.tasks.tuh_referential_tasks import TUH_REFERENTIAL_CHANNELS
from tuh_score import metrics


def statistics(x, indices):
    total = square = 0
    for part in indices.split(256):
        values = x[part.to(x.device)].double()
        total = total + values.sum((0, 2), keepdim=True)
        square = square + values.square().sum((0, 2), keepdim=True)
    n = len(indices) * x.shape[2]
    mean = total / n
    sd = ((square - total * mean) / (n - 1)).sqrt()
    if not torch.isfinite(sd).all() or sd.min() <= 0:
        raise ValueError("Invalid training standard deviation")
    return mean, sd


def steps(z, mean, sd):
    return ((z - mean) / sd).float().unflatten(2, (-1, 50)).transpose(1, 2).flatten(2)


class Schema(SampleBuilder):
    def __init__(self, examples):
        super().__init__({"signal": "tensor"}, {"label": "multiclass"})
        self.rows = [dict(signal=x.cpu(), label=i) for i, x in enumerate(examples)]
        self.fit(self.rows)
        if self.output_processors["label"].label_vocab != {i: i for i in range(len(examples))}:
            raise ValueError("Unexpected class order")

    def __iter__(self):
        return iter(self.rows)


def schedule(cfg, updates):
    if updates < 1:
        raise ValueError("Need at least one complete effective batch")
    warm = cfg["warmup_epochs"] * updates
    cosine = np.linspace(0, np.pi, cfg["epochs"] * updates - warm)
    peak, floor = cfg["learning_rate"], cfg["min_lr"]
    return np.r_[np.linspace(0, peak, warm), floor + (peak - floor) * .5 * (1 + np.cos(cosine))]


def make_model(examples, spec, base, lr, checkpoint, device):
    cfg = spec["training"] if base else spec["baseline"]["training"]
    schema = Schema(examples)
    if base:
        model = LaBraM(schema, ch_names=TUH_REFERENTIAL_CHANNELS, **spec["reproduction"]["params"])
        model.load_pretrained_weights(str(checkpoint), map_location="cpu")
    else:
        keys = ("embedding_dim", "hidden_dim", "num_layers", "dropout", "bidirectional")
        model = RNN(schema, rnn_type="GRU", **{k: cfg[k] for k in keys})
    model.to(device)
    params = (layer_decay_param_groups(model, lr, cfg["layer_decay"], cfg["weight_decay"])
              if base else model.parameters())
    return model, params


def fit(dataset, spec, seed, base, lr, folder, checkpoint, device):
    x, meta, splits = dataset
    train, val, test = splits[seed]
    folder.mkdir(parents=True)
    torch.manual_seed(seed)
    cfg = spec["training"] if base else spec["baseline"]["training"]
    batch = cfg["batch_size"]
    accum = cfg["accumulation"] if base else 1
    epochs = cfg["epochs"] if base else cfg["max_epochs"]
    updates = len(train) // (batch * accum) if base else math.ceil(len(train) / batch)
    rates = schedule(cfg, updates) if base else np.full(epochs * updates, lr)
    labels = meta["label"][train.numpy()]
    examples = train[[np.flatnonzero(labels == i)[0] for i in range(len(np.unique(labels)))]]
    if not base:
        mean, sd = statistics(x, train)
        np.savez(folder / "stats.npz", mean=mean.cpu().numpy(), sd=sd.cpu().numpy())
        mean, sd = mean.to(device), sd.to(device)

    def features(idx):
        z = x[idx.to(x.device)].to(device)
        return z if base else steps(z, mean, sd)

    model, params = make_model(features(examples), spec, base, lr, checkpoint, device)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0., eps=1e-8)
    ratios = [group["lr"] / lr for group in opt.param_groups]
    y = torch.from_numpy(meta["label"]).long()

    def logits(idx):
        return model(signal=features(idx))["logit"]

    @torch.no_grad()
    def predict(idx):
        model.eval()
        p = torch.cat([logits(i).softmax(1) for i in idx.split(batch)]).cpu().numpy()
        return metrics(meta["label"][idx.numpy()], p), p

    history = []
    best, chosen = -math.inf, 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = train[torch.randperm(len(train))]
        if base:
            order = order[:updates * accum * batch]
        losses = []
        for j, ids in enumerate(order.split(accum * batch)):
            rate = float(rates[(epoch - 1) * updates + j])
            for group, ratio in zip(opt.param_groups, ratios):
                group["lr"] = rate * ratio
            opt.zero_grad(set_to_none=True)
            for idx in ids.split(batch):
                loss = F.cross_entropy(logits(idx), y[idx].to(device),
                                       label_smoothing=cfg.get("label_smoothing", 0.))
                losses.append(loss.detach())
                (loss / accum).backward()
            if not base:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"],
                                               error_if_nonfinite=True)
            opt.step()
        losses = torch.stack(losses).cpu().numpy()
        if not np.isfinite(losses).all():
            raise ValueError("Non-finite loss")
        scores, prob = predict(val)
        np.savez(folder / f"epoch{epoch}.npz", order=order.numpy(), prob=prob, loss=losses,
                 lr=rates[(epoch - 1) * updates:epoch * updates])
        history.append(dict(epoch=epoch, metrics=scores, loss=float(losses.mean())))
        (folder / "history.json").write_text(json.dumps(history, allow_nan=False))
        if scores[cfg["monitor"]] > best:
            best, chosen = scores[cfg["monitor"]], epoch
            torch.save(model.state_dict(), folder / "best.pt")
        print(folder.name, seed, epoch, scores, flush=True)
        if not base and epoch - chosen >= cfg["patience"]:
            break
    model.load_state_dict(torch.load(folder / "best.pt", weights_only=True, map_location="cpu"))
    scores, prob = predict(test)
    np.savez(folder / "test.npz", prob=prob, pred=prob.argmax(1),
             **{k: meta[k][test.numpy()] for k in ("label", "patient_id", "window_id")})
    return dict(epoch=chosen, best=best, test=scores)
