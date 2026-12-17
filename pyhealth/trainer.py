import copy
import inspect
import logging
import math
import os
from datetime import datetime
from typing import Callable, Dict, List, Optional, Type

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm
from tqdm.autonotebook import trange

from pyhealth.metrics.multilabel import multilabel_metrics_fn
from pyhealth.processors import (
    PROCESSOR_REGISTRY,
    LabelProcessor,
    MultiLabelProcessor,
)
from pyhealth.utils import create_directory

logger = logging.getLogger(__name__)


def _cpu_state_dict(model: nn.Module) -> dict:
    """A detached CPU copy of the model's state, safe from later updates."""
    return {
        key: value.detach().to("cpu", copy=True) if torch.is_tensor(value) else copy.deepcopy(value)
        for key, value in model.state_dict().items()
    }


def is_best(best_score: float, score: float, monitor_criterion: str) -> bool:
    if monitor_criterion == "max":
        return score > best_score
    elif monitor_criterion == "min":
        return score < best_score
    else:
        raise ValueError(f"Monitor criterion {monitor_criterion} is not supported")


def set_logger(log_path: str) -> None:
    create_directory(log_path)
    log_filename = os.path.join(log_path, "log.txt")
    handler = logging.FileHandler(log_filename)
    formatter = logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return


def get_metrics_fn(mode: str) -> Callable:
    """Returns the metrics function for a label kind.

    Args:
        mode: A label processor's :attr:`~pyhealth.processors.LabelProcessor.mode`,
            e.g. ``"binary"`` or ``"timeseries_regression"``.

    Returns:
        That processor's :meth:`~pyhealth.processors.LabelProcessor.metrics_fn`.
        The ``timeseries_*`` ones take one array per sample over its labeled
        steps.

    Examples:
        >>> import numpy as np
        >>> get_metrics_fn("binary")(np.array([0, 1]), np.array([0.2, 0.9]), metrics=["roc_auc"])
        {'roc_auc': 1.0}
    """
    cls = PROCESSOR_REGISTRY.get(mode)
    if not (inspect.isclass(cls) and issubclass(cls, LabelProcessor)):
        raise ValueError(f"Mode {mode} is not supported")
    return cls.metrics_fn


def _label_processor(model: nn.Module) -> LabelProcessor | None:
    """The label processor that scores ``model``'s outputs, or None.

    A :class:`~pyhealth.models.BaseModel` has its single label processor; any
    other module with a ``mode`` attribute is scored as that label kind.
    """
    processors = getattr(model, "label_processors", None)
    if processors is not None:
        return next(iter(processors.values())) if len(processors) == 1 else None
    mode = getattr(model, "mode", None)
    if mode is None:
        return None
    cls = PROCESSOR_REGISTRY.get(mode)
    if not (inspect.isclass(cls) and issubclass(cls, LabelProcessor)):
        raise ValueError(f"Mode {mode} is not supported")
    return cls()


def model_metrics_kwargs(model: nn.Module, metrics_fn: Callable) -> dict:
    """Extra keyword arguments that ``metrics_fn`` should get for ``model``.

    Drug recommendation models (ARMR, GAMENet, MICRON, MoleRec, SafeDrug) keep their
    drug-drug interaction matrix in ``ddi_adj_matrix``. The ``"ddi"`` metric is
    scored against it rather than the shared ``ddi_adj.npy`` cache file, which
    another model or process may have overwritten. Other models and metrics
    functions get no extra arguments.

    Args:
        model: The model being evaluated.
        metrics_fn: The metrics function, e.g. from :func:`get_metrics_fn` or a
            label processor's ``metrics_fn``.

    Returns:
        Keyword arguments to pass to ``metrics_fn``, possibly empty.

    Examples:
        >>> import numpy as np
        >>> import torch
        >>> from pyhealth.trainer import get_metrics_fn, model_metrics_kwargs
        >>> model = torch.nn.Linear(2, 2)
        >>> model.ddi_adj_matrix = np.eye(2)
        >>> list(model_metrics_kwargs(model, get_metrics_fn("multilabel")))
        ['ddi_adj']
        >>> model_metrics_kwargs(model, get_metrics_fn("binary"))
        {}
    """
    ddi_adj = getattr(model, "ddi_adj_matrix", None)
    multilabel = (multilabel_metrics_fn, MultiLabelProcessor.metrics_fn)
    if ddi_adj is not None and metrics_fn in multilabel:
        return {"ddi_adj": ddi_adj}
    return {}


class Trainer:
    """Trainer for PyTorch models.

    Args:
        model: PyTorch model.
        checkpoint_path: Path to the checkpoint. Default is None, which means
            the model will be randomly initialized.
        metrics: List of metric names to be calculated. Default is None, which
            means the default metrics in each metrics_fn will be used.
        device: Device to be used for training. Default is None, which means
            the device will be GPU if available, otherwise CPU.
        enable_logging: Whether to enable logging. Default is True.
        output_path: Path to save the output. Default is "./output".
        exp_name: Name of the experiment. Default is current datetime.

    Examples:
        >>> from pyhealth.trainer import Trainer
        >>> trainer = Trainer(model=model, metrics=["pr_auc", "roc_auc"])  # doctest: +SKIP
        >>> trainer.train(train_loader, val_loader, epochs=5)  # doctest: +SKIP
        >>> trainer.evaluate(test_loader)  # doctest: +SKIP
        {'pr_auc': ..., 'roc_auc': ..., 'loss': ...}
    """

    def __init__(
        self,
        model: nn.Module,
        checkpoint_path: Optional[str] = None,
        metrics: Optional[List[str]] = None,
        device: Optional[str] = None,
        enable_logging: bool = True,
        output_path: Optional[str] = None,
        exp_name: Optional[str] = None,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = model
        self.metrics = metrics
        self.device = device

        # set logger
        if enable_logging:
            if output_path is None:
                output_path = os.path.join(os.getcwd(), "output")
            if exp_name is None:
                exp_name = datetime.now().strftime("%Y%m%d-%H%M%S")
            self.exp_path = os.path.join(output_path, exp_name)
            set_logger(self.exp_path)
        else:
            self.exp_path = None

        # set device
        self.model.to(self.device)

        # logging
        logger.info(self.model)
        logger.info(f"Metrics: {self.metrics}")
        logger.info(f"Device: {self.device}")

        # load checkpoint
        if checkpoint_path is not None:
            logger.info(f"Loading checkpoint from {checkpoint_path}")
            self.load_ckpt(checkpoint_path)

        logger.info("")
        return

    def train(
        self,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        test_dataloader: Optional[DataLoader] = None,
        epochs: int = 5,
        optimizer_class: Type[Optimizer] = torch.optim.Adam,
        optimizer_params: Optional[Dict[str, object]] = None,
        steps_per_epoch: int = None,
        evaluation_steps: int = 1,
        weight_decay: float = 0.0,
        max_grad_norm: float = None,
        monitor: Optional[str] = None,
        monitor_criterion: str = "max",
        load_best_model_at_last: bool = True,
        patience=None,
        keep_best_in_memory: bool = True,
    ):
        """Trains the model.

        Args:
            train_dataloader: Dataloader for training.
            val_dataloader: Dataloader for validation. Default is None.
            test_dataloader: Dataloader for testing. Default is None.
            epochs: Number of epochs. Default is 5.
            optimizer_class: Optimizer class. Default is torch.optim.Adam.
            optimizer_params: Parameters for the optimizer. Default is {"lr": 1e-3}.
            steps_per_epoch: Number of steps per epoch. Default is None.
            weight_decay: Weight decay. Default is 0.0.
            max_grad_norm: Maximum gradient norm. Default is None.
            monitor: Metric name to monitor. Default is None.
            monitor_criterion: Criterion to monitor. Default is "max".
            load_best_model_at_last: Whether to load the best model at the last.
                Default is True.
            patience: Number of epochs to wait for improvement before early stopping.
                Default is None, which means no early stopping.
            keep_best_in_memory: When ``monitor`` is set and the trainer has no
                output directory (``enable_logging=False``), keep a CPU copy of
                the best epoch's weights in memory so ``load_best_model_at_last``
                can restore them. This costs one extra copy of the model's
                weights in CPU memory; set False to save it, in which case the
                last epoch's weights are kept (with a warning). With an output
                directory the best weights are saved to ``best.ckpt`` instead.
                Default is True.

        Raises:
            TypeError: If the model is fit outside the trainer (it sets
                ``fit_outside_trainer``, e.g. ``XGBoostModel``); call
                ``model.fit(...)`` instead.
        """
        if getattr(self.model, "fit_outside_trainer", False):
            name = type(self.model).__name__
            raise TypeError(
                f"{name} has no parameters for Trainer.train to optimize. Fit it "
                f"with model.fit(train_dataloader, val_dataloader), then use "
                f"Trainer.evaluate / inference / save_ckpt as usual."
            )
        if optimizer_params is None:
            optimizer_params = {"lr": 1e-3}

        # logging
        logger.info("Training:")
        logger.info(f"Batch size: {train_dataloader.batch_size}")
        logger.info(f"Optimizer: {optimizer_class}")
        logger.info(f"Optimizer params: {optimizer_params}")
        logger.info(f"Weight decay: {weight_decay}")
        logger.info(f"Max grad norm: {max_grad_norm}")
        logger.info(f"Val dataloader: {val_dataloader}")
        logger.info(f"Monitor: {monitor}")
        logger.info(f"Monitor criterion: {monitor_criterion}")
        logger.info(f"Epochs: {epochs}")
        logger.info(f"Patience: {patience}")

        # set optimizer
        param = list(self.model.named_parameters())
        no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in param if not any(nd in n for nd in no_decay)],
                "weight_decay": weight_decay,
            },
            {
                "params": [p for n, p in param if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        optimizer = optimizer_class(optimizer_grouped_parameters, **optimizer_params)

        # initialize
        data_iterator = iter(train_dataloader)
        best_score = -1 * float("inf") if monitor_criterion == "max" else float("inf")
        best_state = None
        best_saved_this_run = False
        restore_from_memory = (
            load_best_model_at_last
            and monitor is not None
            and val_dataloader is not None
            and self.exp_path is None
        )
        if restore_from_memory and not keep_best_in_memory:
            logger.warning(
                "No output directory and keep_best_in_memory=False: the model "
                "will keep the last epoch's weights, not the best epoch's."
            )
            restore_from_memory = False
        if steps_per_epoch is None:
            steps_per_epoch = len(train_dataloader)
        global_step = 0
        patience_counter = 0

        # epoch training loop
        for epoch in range(epochs):
            training_loss = []
            self.model.zero_grad()
            self.model.train()
            # batch training loop
            logger.info("")
            for _ in trange(
                steps_per_epoch,
                desc=f"Epoch {epoch} / {epochs}",
                smoothing=0.05,
            ):
                try:
                    data = next(data_iterator)
                except StopIteration:
                    data_iterator = iter(train_dataloader)
                    data = next(data_iterator)
                # forward
                output = self.model(**data)
                loss = output["loss"]
                # backward
                loss.backward()
                if max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), max_grad_norm
                    )
                # update
                optimizer.step()
                optimizer.zero_grad()
                training_loss.append(loss.item())
                global_step += 1
            # log and save
            logger.info(f"--- Train epoch-{epoch}, step-{global_step} ---")
            logger.info(f"loss: {sum(training_loss) / len(training_loss):.4f}")
            if self.exp_path is not None:
                self.save_ckpt(os.path.join(self.exp_path, "last.ckpt"))

            # validation
            if val_dataloader is not None:
                scores = self.evaluate(val_dataloader)
                logger.info(f"--- Eval epoch-{epoch}, step-{global_step} ---")
                for key in scores.keys():
                    logger.info("{}: {:.4f}".format(key, scores[key]))
                # save best model
                if monitor is not None:
                    if monitor not in scores:
                        raise KeyError(
                            f"Monitored validation metric {monitor!r} not found "
                            f"in evaluation scores {sorted(scores)}."
                        )
                    score = scores[monitor]
                    if not math.isfinite(score):
                        logger.warning(
                            f"Monitored validation metric '{monitor}' is "
                            f"non-finite ({score}) at epoch-{epoch}, "
                            f"step-{global_step}; skipping checkpoint update."
                        )
                        patience_counter += 1
                        if patience is not None and patience_counter >= patience:
                            logger.info(
                                f"Early stopping at epoch-{epoch}, step-{global_step}"
                            )
                            break
                    elif is_best(best_score, score, monitor_criterion):
                        logger.info(
                            f"New best {monitor} score ({score:.4f}) "
                            f"at epoch-{epoch}, step-{global_step}"
                        )
                        best_score = score
                        patience_counter = 0
                        if self.exp_path is not None:
                            self.save_ckpt(os.path.join(self.exp_path, "best.ckpt"))
                            best_saved_this_run = True
                        elif restore_from_memory:
                            best_state = _cpu_state_dict(self.model)
                            best_saved_this_run = True
                    else:
                        patience_counter += 1
                        # early stopping
                        if patience is not None and patience_counter >= patience:
                            logger.info(
                                f"Early stopping at epoch-{epoch}, step-{global_step}"
                            )
                            break

        # load best model
        if (
            load_best_model_at_last
            and best_saved_this_run
            and self.exp_path is not None
            and os.path.isfile(os.path.join(self.exp_path, "best.ckpt"))
        ):
            logger.info("Loaded best model")
            self.load_ckpt(os.path.join(self.exp_path, "best.ckpt"))
        elif restore_from_memory and best_saved_this_run and best_state is not None:
            logger.info("Loaded best model (kept in memory)")
            self.model.load_state_dict(best_state)
        elif (
            load_best_model_at_last
            and monitor is not None
            and val_dataloader is not None
            and not best_saved_this_run
        ):
            logger.warning(
                f"No finite validation score for monitor {monitor!r} was "
                "recorded during this run; keeping final epoch weights."
            )

        # test
        if test_dataloader is not None:
            scores = self.evaluate(test_dataloader)
            logger.info("--- Test ---")
            for key in scores.keys():
                logger.info("{}: {:.4f}".format(key, scores[key]))

        return

    def inference(self, dataloader, additional_outputs=None,
                  return_patient_ids=False) -> Dict[str, float]:
        """Model inference.

        Args:
            dataloader: Dataloader for evaluation.
            additional_outputs: List of additional output to collect.
                Defaults to None ([]).

        Returns:
            y_true_all: True labels, as the label processor's
                :meth:`~pyhealth.processors.LabelProcessor.gather` gives them:
                one array, or for the per-step ``timeseries_*`` labels a list
                with one array per sample, over its label records.
            y_prob_all: Predictions, in the same layout.
            loss_mean: Mean loss over batches.
            additional_outputs (only if requested): Dict of additional results.
            patient_ids (only if requested): List of patient ids in the same order as y_true_all/y_prob_all.
        """
        loss_all = []
        y_true_all = []
        y_prob_all = []
        patient_ids = []
        if additional_outputs is not None:
            additional_outputs = {k: [] for k in additional_outputs}
        label = _label_processor(self.model)
        self.model.eval()
        for data in tqdm(dataloader, desc="Evaluation"):
            with torch.no_grad():
                output = self.model(**data)
                loss = output["loss"]
                loss_all.append(loss.item())
                if label is not None:
                    y_true, y_prob = label.to_numpy(output["y_true"], output["y_prob"])
                    y_true_all.extend(y_true)
                    y_prob_all.extend(y_prob)
                else:
                    y_true_all.append(output["y_true"].cpu().numpy())
                    y_prob_all.append(output["y_prob"].cpu().numpy())
                if additional_outputs is not None:
                    for key in additional_outputs.keys():
                        additional_outputs[key].append(output[key].cpu().numpy())
            if return_patient_ids:
                patient_ids.extend(data["patient_id"])
        loss_mean = sum(loss_all) / len(loss_all)
        if label is not None:
            y_true_all, y_prob_all = label.gather(y_true_all, y_prob_all)
        else:
            y_true_all = np.concatenate(y_true_all, axis=0)
            y_prob_all = np.concatenate(y_prob_all, axis=0)
        outputs = [y_true_all, y_prob_all, loss_mean]
        if additional_outputs is not None:
            additional_outputs = {key: np.concatenate(val)
                                  for key, val in additional_outputs.items()}
            outputs.append(additional_outputs)
        if return_patient_ids:
            outputs.append(patient_ids)
        return outputs

    def evaluate(self, dataloader) -> Dict[str, float]:
        """Evaluates the model.

        Args:
            dataloader: Dataloader for evaluation.

        Returns:
            scores: a dictionary of scores.
        """
        label = _label_processor(self.model)
        if label is not None:
            y_true_all, y_prob_all, loss_mean = self.inference(dataloader)
            kwargs = model_metrics_kwargs(self.model, label.metrics_fn)
            scores = self._score_label_predictions(
                label, y_true_all, y_prob_all, kwargs
            )
            scores["loss"] = loss_mean
        else:
            loss_all = []
            for data in tqdm(dataloader, desc="Evaluation"):
                self.model.eval()
                with torch.no_grad():
                    output = self.model(**data)
                    loss = output["loss"]
                    loss_all.append(loss.item())
            loss_mean = sum(loss_all) / len(loss_all)
            scores = {"loss": loss_mean}
        return scores

    def _score_label_predictions(
        self,
        label,
        y_true_all,
        y_prob_all,
        kwargs: dict[str, object],
    ) -> dict[str, float]:
        """Scores predictions via ``label.metrics_fn`` while isolating missing-class AUCs."""
        requested = self.metrics
        if requested is not None and len(requested) == 0:
            return {}

        mode = getattr(label, "mode", None)
        builtin_cls = PROCESSOR_REGISTRY.get(mode)
        uses_builtin_metrics = (
            inspect.isclass(builtin_cls)
            and getattr(type(label).metrics_fn, "__func__", None)
            is getattr(builtin_cls.metrics_fn, "__func__", None)
        )
        if not uses_builtin_metrics or mode not in (
            "binary",
            "timeseries_binary",
            "multiclass",
            "timeseries_multiclass",
        ):
            return label.metrics_fn(
                y_true_all, y_prob_all, metrics=requested, **kwargs
            )

        is_ts = mode.startswith("timeseries_")
        if is_ts:
            non_empty = [np.asarray(a).reshape(-1) for a in y_true_all if len(a) > 0]
            flat_true = np.concatenate(non_empty) if non_empty else np.array([])
        else:
            flat_true = np.asarray(y_true_all).reshape(-1)

        if mode.endswith("binary"):
            metric_list = (
                ["pr_auc", "roc_auc", "f1"] if requested is None else list(requested)
            )
            n_seen = int(np.unique(flat_true).size)
            has_pos = bool(np.any(flat_true == 1))
            undefined = {
                m
                for m in metric_list
                if (m == "roc_auc" and n_seen < 2) or (m == "pr_auc" and not has_pos)
            }
        else:
            metric_list = (
                ["accuracy", "f1_macro", "f1_micro"]
                if requested is None
                else list(requested)
            )
            mc_aucs = {
                "roc_auc_macro_ovo",
                "roc_auc_macro_ovr",
                "roc_auc_weighted_ovo",
                "roc_auc_weighted_ovr",
            }
            if is_ts:
                n_cols = next(
                    (
                        int(np.asarray(p).shape[-1])
                        for p in y_prob_all
                        if np.asarray(p).size > 0
                    ),
                    0,
                )
            else:
                n_cols = int(np.asarray(y_prob_all).shape[-1]) if flat_true.size else 0
            n_seen = int(np.unique(flat_true).size)
            undefined = {m for m in metric_list if m in mc_aucs and n_seen != n_cols}

        if not undefined:
            return label.metrics_fn(
                y_true_all, y_prob_all, metrics=requested, **kwargs
            )

        defined = [m for m in metric_list if m not in undefined]
        scores = (
            dict(label.metrics_fn(y_true_all, y_prob_all, metrics=defined, **kwargs))
            if defined
            else {}
        )
        for name in metric_list:
            if name in undefined:
                scores[name] = float("nan")
        return scores

    def save_ckpt(self, ckpt_path: str) -> None:
        """Saves the model checkpoint."""
        state_dict = self.model.state_dict()
        torch.save(state_dict, ckpt_path)
        return

    def load_ckpt(self, ckpt_path: str) -> None:
        """Saves the model checkpoint."""
        state_dict = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
        return


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision import datasets, transforms

    from pyhealth.datasets.utils import collate_fn_dict


    class MNISTDataset(Dataset):
        def __init__(self, train=True):
            transform = transforms.Compose(
                [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
            )
            self.dataset = datasets.MNIST(
                "../data", train=train, download=True, transform=transform
            )

        def __getitem__(self, index):
            x, y = self.dataset[index]
            return {"x": x, "y": y}

        def __len__(self):
            return len(self.dataset)


    class Model(nn.Module):
        def __init__(self):
            super(Model, self).__init__()
            self.mode = "multiclass"
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.conv1 = nn.Conv2d(1, 32, 3, 1)
            self.conv2 = nn.Conv2d(32, 64, 3, 1)
            self.dropout1 = nn.Dropout(0.25)
            self.dropout2 = nn.Dropout(0.5)
            self.fc1 = nn.Linear(9216, 128)
            self.fc2 = nn.Linear(128, 10)
            self.loss = nn.CrossEntropyLoss()

        def forward(self, x, y, **kwargs):
            x = torch.stack(x, dim=0).to(self.device)
            y = torch.tensor(y).to(self.device)
            x = self.conv1(x)
            x = torch.relu(x)
            x = self.conv2(x)
            x = torch.relu(x)
            x = torch.max_pool2d(x, 2)
            x = self.dropout1(x)
            x = torch.flatten(x, 1)
            x = self.fc1(x)
            x = torch.relu(x)
            x = self.dropout2(x)
            x = self.fc2(x)
            loss = self.loss(x, y)
            y_prob = torch.softmax(x, dim=1)
            return {"loss": loss, "y_prob": y_prob, "y_true": y}


    train_dataset = MNISTDataset(train=True)
    val_dataset = MNISTDataset(train=False)

    train_dataloader = DataLoader(
        train_dataset, collate_fn=collate_fn_dict, batch_size=64, shuffle=True
    )
    val_dataloader = DataLoader(
        val_dataset, collate_fn=collate_fn_dict, batch_size=64, shuffle=False
    )

    model = Model()

    trainer = Trainer(model, device="cuda" if torch.cuda.is_available() else "cpu")
    trainer.train(
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        monitor="accuracy",
        epochs=5,
        test_dataloader=val_dataloader,
    )
