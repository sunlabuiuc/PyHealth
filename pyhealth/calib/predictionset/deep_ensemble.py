"""Deep ensemble prediction sets: a baseline without a coverage guarantee.

Lakshminarayanan, Pritzel and Blundell, "Simple and Scalable Predictive
Uncertainty Estimation using Deep Ensembles", NeurIPS 2017,
https://arxiv.org/abs/1612.01474. Several networks of one architecture are trained
on the same training set from different random initializations, and for
classification their predicted probabilities are averaged with equal weights. The
paper recommends five members, each trained on the whole training set (it found
that bagging hurt); its adversarial training is optional and is a choice made when
the members are trained. The set holds the most probable classes until their
probability reaches ``1 - alpha``. Nothing is calibrated, so coverage is not
guaranteed.

The paper's regression ensemble needs networks that predict a mean and a variance;
only classification is implemented here.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from pyhealth.calib.base_classes import SetPredictor, _BinaryClassView
from pyhealth.calib.predictionset.mc_dropout import top_probability_sets

__all__ = ["DeepEnsemble"]


class DeepEnsemble(SetPredictor):
    """Prediction sets from a deep ensemble (no coverage guarantee).

    Args:
        models: Two or more trained multiclass or binary models of the same task,
            all on the same device. Train each one on the same training set with
            its own random seed (initialization and shuffling); the paper uses
            five.
        alpha: The set must hold at least ``1 - alpha`` averaged probability.

    Examples:
        >>> import torch
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import RNN
        >>> samples = [{"patient_id": str(i), "codes": ["a", "b"], "label": i % 3} for i in range(9)]
        >>> data = create_sample_dataset(samples, {"codes": "sequence"}, {"label": "multiclass"}, in_memory=True)
        >>> members = []
        >>> for seed in range(5):  # train each member here, for example with Trainer
        ...     _ = torch.manual_seed(seed)
        ...     members.append(RNN(data))
        >>> predictor = DeepEnsemble(members, alpha=0.1).eval()
        >>> batch = next(iter(get_dataloader(data, batch_size=3)))
        >>> predictor(**batch)["y_predset"].shape
        torch.Size([3, 3])
    """

    def __init__(self, models, alpha: float = 0.1, **kwargs) -> None:
        if isinstance(models, nn.Module):
            raise TypeError("models must be a list of trained models, not one model")
        models = list(models)
        if len(models) < 2:
            raise ValueError("a deep ensemble needs at least two models")
        if len({id(model) for model in models}) != len(models):
            raise ValueError("the members must be different models, not one model listed twice")
        first = models[0]
        super().__init__(first, **kwargs)
        if self.mode not in ("multiclass", "binary"):
            raise NotImplementedError("DeepEnsemble builds sets for binary and multiclass models")
        for model in models[1:]:
            if getattr(model, "mode", None) != self.mode:
                raise ValueError("all members must have the same mode")
            if getattr(model, "label_keys", None) != getattr(first, "label_keys", None):
                raise ValueError("all members must predict the same label")
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)) or not 0.0 < float(alpha) < 1.0:
            raise ValueError(f"alpha must be a float in (0, 1), got {alpha!r}")
        self.alpha = float(alpha)
        # self.model is the first member (seen as two classes if binary); these are the rest
        self.others = nn.ModuleList(
            _BinaryClassView(model) if self.mode == "binary" else model for model in models[1:]
        )
        self.device = getattr(first, "device", "cpu")
        for member in self._members():
            member.eval()

    def _members(self) -> list[nn.Module]:
        return [self.model, *self.others]

    def calibrate(self, cal_dataset):
        """Nothing is calibrated: the baseline uses the averaged probabilities as they are."""

    def member_probabilities(self, **kwargs) -> torch.Tensor:
        """Probabilities of every member, shape ``(members, n, classes)``.

        Binary models give two columns, for the labels 0 and 1. The spread across
        the first axis shows how much the members disagree.
        """
        with torch.no_grad():
            return self._stack([member(**kwargs) for member in self._members()])

    @staticmethod
    def _stack(outputs) -> torch.Tensor:
        shapes = {tuple(output["y_prob"].shape) for output in outputs}
        if len(shapes) != 1:
            raise ValueError(f"the members disagree on the output shape: {sorted(shapes)}")
        return torch.stack([output["y_prob"] for output in outputs])

    def _predict(self, **kwargs) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            outputs = [member(**kwargs) for member in self._members()]
        probs = self._stack(outputs).mean(0)
        out = {"y_prob": probs, "y_predset": top_probability_sets(probs, self.alpha)}
        if "y_true" in outputs[0]:
            out["y_true"] = outputs[0]["y_true"]
            # negative log likelihood of the averaged probabilities, one of the paper's measures
            labels = out["y_true"].reshape(-1, 1).long().to(probs.device)
            out["loss"] = -probs.gather(1, labels).clamp_min(1e-12).log().mean()
        if self.mode == "binary":
            native = outputs[0]["_binary_outputs"]
            out["_binary_outputs"] = {"y_prob": probs[:, 1:]}
            if "y_true" in native:
                out["_binary_outputs"]["y_true"] = native["y_true"]
        return out
