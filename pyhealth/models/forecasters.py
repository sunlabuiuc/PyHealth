"""Trainable multichannel forecasters: a window of context in, the next ``horizon`` steps out.

All models read ``x`` of shape ``[batch, context, channels]`` and return ``y_prob``, the forecast ``[batch, horizon, channels]``; with the
target ``y`` in the batch they also return ``loss`` (mean squared error over observed values) and ``y_true``. Like
:class:`~pyhealth.models.SurvivalMDN` they score something other than a label, so ``label_processors`` is empty; ``mode`` is
``"forecast"`` and the Trainer reports only the loss. Missing (non-finite) context values are forward-filled per channel, and are 0 before
the channel's first observation. Every model predicts the change from the last context value, which makes a model that outputs zero the persistence (last value) forecast.

* ``LastValueForecaster``: persistence, the repeat of the last context value (no trainable weights beyond a dummy).
* ``LinearForecaster``: one linear map from the context steps to the horizon steps, shared by the channels (the DLinear baseline of
  Zeng, Chen, Zhang and Xu, "Are transformers effective for time series forecasting?", AAAI 2023, without the decomposition).
* ``GRUForecaster``: a GRU over the context, its last state mapped to the horizon.
* ``TCNForecaster``: causal dilated convolutions (Bai, Kolter and Koltun, "An empirical evaluation of generic convolutional and recurrent
  networks for sequence modeling", 2018), last time step mapped to the horizon.
* ``TransformerForecaster``: an encoder over the context steps with learned positions, last token mapped to the horizon.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel
from pyhealth.processors import LabelProcessor

__all__ = [
    "GRUForecaster",
    "LastValueForecaster",
    "LinearForecaster",
    "TCNForecaster",
    "TransformerForecaster",
]


def _tensor(value) -> Tensor:
    return value[0] if isinstance(value, tuple) else value


def _forward_fill(x: Tensor) -> Tensor:
    """``[batch, context, channels]`` with each gap filled by the channel's last observed value, 0 before the first one."""
    seen = torch.isfinite(x)
    step = torch.arange(1, x.shape[1] + 1, device=x.device)[None, :, None]
    latest = torch.cummax(torch.where(seen, step, 0), dim=1).values  # 1-based step of the last observation, 0 if none yet
    filled = torch.gather(torch.where(seen, x, 0.0), 1, (latest - 1).clamp_min(0))
    return torch.where(latest > 0, filled, 0.0)


class _Forecaster(BaseModel):
    """Shared input handling, last-value residual and loss."""

    @property
    def label_processors(self) -> dict[str, LabelProcessor]:
        """None: the forecast is scored by the model, not as a label."""
        return {}

    @property
    def mode(self) -> str:
        """``"forecast"``: the benchmark stores the outputs and names them so (the Trainer reports only the loss)."""
        return "forecast"

    def __init__(
        self,
        dataset: SampleDataset,
        input_key: str = "x",
        target_key: str = "y",
        context_length: int | None = None,
        horizon: int | None = None,
        channels: int | None = None,
    ) -> None:
        super().__init__(dataset)
        if input_key not in dataset.input_schema:
            raise ValueError(f"input_key {input_key!r} is not in dataset.input_schema")
        if target_key not in dataset.output_schema:
            raise ValueError(f"target_key {target_key!r} is not in dataset.output_schema")
        self.input_key, self.target_key = input_key, target_key
        if None in (context_length, horizon, channels):
            sample = dataset[0]
            x, y = torch.as_tensor(_tensor(sample[input_key])), torch.as_tensor(_tensor(sample[target_key]))
            if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
                raise ValueError("a forecasting sample has x [context, channels] and y [horizon, channels]")
            context_length, channels, horizon = x.shape[0], x.shape[1], y.shape[0]
        self.context_length, self.horizon, self.channels = int(context_length), int(horizon), int(channels)
        self.anchor = nn.Parameter(torch.zeros(1))        # keeps the persistence model trainable (the Trainer needs a parameter)

    def _change(self, centred: Tensor) -> Tensor:
        """Forecast of the change from the last value, ``[batch, horizon, channels]``; ``centred`` is ``[batch, context, channels]``."""
        raise NotImplementedError

    def forward(self, **kwargs) -> dict[str, Tensor]:
        if self.input_key not in kwargs:
            raise KeyError(f"Missing required batch field: {self.input_key}")
        x = torch.as_tensor(_tensor(kwargs[self.input_key]), dtype=torch.float32, device=self.device)
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.context_length, self.channels):
            raise ValueError(f"x must have shape [batch, {self.context_length}, {self.channels}]; received {tuple(x.shape)}")
        x = _forward_fill(x)
        last = x[:, -1:, :]
        forecast = last + self._change(x - last) + 0.0 * self.anchor
        out = {"y_prob": forecast}
        if self.target_key in kwargs:
            y = torch.as_tensor(_tensor(kwargs[self.target_key]), dtype=torch.float32, device=self.device)
            seen = torch.isfinite(y)
            out["y_true"] = y
            out["loss"] = F.mse_loss(forecast[seen], y[seen])
        return out


class LastValueForecaster(_Forecaster):
    """Persistence forecast: the last context value, repeated.

Examples:
    >>> LastValueForecaster.__name__
    'LastValueForecaster'

    Examples:
        >>> import numpy as np
        >>> from pyhealth.datasets import create_sample_dataset
        >>> samples = [{"patient_id": f"p{i}", "x": np.zeros((8, 2), dtype=np.float32), "x_time": np.arange(8, dtype=np.float32), "y_time": np.arange(8, 11, dtype=np.float32), "y": np.zeros((3, 2), dtype=np.float32)} for i in range(4)]
        >>> data = create_sample_dataset(samples, {"x": "tensor", "x_time": "tensor", "y_time": "tensor"}, {"y": "tensor"})
        >>> LastValueForecaster(data).horizon
        3
    """

    def _change(self, centred: Tensor) -> Tensor:
        return torch.zeros(centred.shape[0], self.horizon, self.channels, device=centred.device, dtype=centred.dtype)


class LinearForecaster(_Forecaster):
    """One linear map from context steps to horizon steps, shared by the channels.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.datasets import create_sample_dataset
        >>> samples = [{"patient_id": f"p{i}", "x": np.zeros((8, 2), dtype=np.float32), "x_time": np.arange(8, dtype=np.float32), "y_time": np.arange(8, 11, dtype=np.float32), "y": np.zeros((3, 2), dtype=np.float32)} for i in range(4)]
        >>> data = create_sample_dataset(samples, {"x": "tensor", "x_time": "tensor", "y_time": "tensor"}, {"y": "tensor"})
        >>> LinearForecaster(data).horizon
        3
    """

    def __init__(self, dataset: SampleDataset, **kwargs) -> None:
        super().__init__(dataset, **kwargs)
        self.map = nn.Linear(self.context_length, self.horizon)
        nn.init.zeros_(self.map.weight)
        nn.init.zeros_(self.map.bias)

    def _change(self, centred: Tensor) -> Tensor:
        return self.map(centred.transpose(1, 2)).transpose(1, 2)


class GRUForecaster(_Forecaster):
    """A GRU over the context; the last state is mapped to the whole horizon.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.datasets import create_sample_dataset
        >>> samples = [{"patient_id": f"p{i}", "x": np.zeros((8, 2), dtype=np.float32), "x_time": np.arange(8, dtype=np.float32), "y_time": np.arange(8, 11, dtype=np.float32), "y": np.zeros((3, 2), dtype=np.float32)} for i in range(4)]
        >>> data = create_sample_dataset(samples, {"x": "tensor", "x_time": "tensor", "y_time": "tensor"}, {"y": "tensor"})
        >>> GRUForecaster(data, hidden_dim=4).horizon
        3
    """

    def __init__(self, dataset: SampleDataset, hidden_dim: int = 64, num_layers: int = 1, dropout: float = 0.0, **kwargs) -> None:
        super().__init__(dataset, **kwargs)
        self.gru = nn.GRU(self.channels, int(hidden_dim), int(num_layers), batch_first=True, dropout=float(dropout) if num_layers > 1 else 0.0)
        self.head = nn.Linear(int(hidden_dim), self.horizon * self.channels)

    def _change(self, centred: Tensor) -> Tensor:
        _, state = self.gru(centred)
        return self.head(state[-1]).reshape(-1, self.horizon, self.channels)


class TCNForecaster(_Forecaster):
    """Causal dilated convolutions; the last time step is mapped to the whole horizon.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.datasets import create_sample_dataset
        >>> samples = [{"patient_id": f"p{i}", "x": np.zeros((8, 2), dtype=np.float32), "x_time": np.arange(8, dtype=np.float32), "y_time": np.arange(8, 11, dtype=np.float32), "y": np.zeros((3, 2), dtype=np.float32)} for i in range(4)]
        >>> data = create_sample_dataset(samples, {"x": "tensor", "x_time": "tensor", "y_time": "tensor"}, {"y": "tensor"})
        >>> TCNForecaster(data, hidden_dim=4, levels=2).horizon
        3
    """

    def __init__(self, dataset: SampleDataset, hidden_dim: int = 32, levels: int = 3, kernel_size: int = 3, **kwargs) -> None:
        super().__init__(dataset, **kwargs)
        layers, width = [], self.channels
        for level in range(int(levels)):
            dilation = 2**level
            layers += [nn.ConstantPad1d(((int(kernel_size) - 1) * dilation, 0), 0.0), nn.Conv1d(width, int(hidden_dim), int(kernel_size), dilation=dilation), nn.ReLU()]
            width = int(hidden_dim)
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(width, self.horizon * self.channels)

    def _change(self, centred: Tensor) -> Tensor:
        features = self.net(centred.transpose(1, 2))[:, :, -1]
        return self.head(features).reshape(-1, self.horizon, self.channels)


class TransformerForecaster(_Forecaster):
    """An encoder over the context steps with learned positions; the last token is mapped to the horizon.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.datasets import create_sample_dataset
        >>> samples = [{"patient_id": f"p{i}", "x": np.zeros((8, 2), dtype=np.float32), "x_time": np.arange(8, dtype=np.float32), "y_time": np.arange(8, 11, dtype=np.float32), "y": np.zeros((3, 2), dtype=np.float32)} for i in range(4)]
        >>> data = create_sample_dataset(samples, {"x": "tensor", "x_time": "tensor", "y_time": "tensor"}, {"y": "tensor"})
        >>> TransformerForecaster(data, hidden_dim=8, num_heads=2, num_layers=1).horizon
        3
    """

    def __init__(self, dataset: SampleDataset, hidden_dim: int = 32, num_heads: int = 4, num_layers: int = 2, dropout: float = 0.1, **kwargs) -> None:
        super().__init__(dataset, **kwargs)
        self.embed = nn.Linear(self.channels, int(hidden_dim))
        self.position = nn.Parameter(torch.zeros(1, self.context_length, int(hidden_dim)))
        layer = nn.TransformerEncoderLayer(int(hidden_dim), int(num_heads), int(hidden_dim) * 2, float(dropout), batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, int(num_layers))
        self.head = nn.Linear(int(hidden_dim), self.horizon * self.channels)

    def _change(self, centred: Tensor) -> Tensor:
        tokens = self.encoder(self.embed(centred) + self.position)
        return self.head(tokens[:, -1]).reshape(-1, self.horizon, self.channels)
