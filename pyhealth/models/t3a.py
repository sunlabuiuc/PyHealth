"""T3A: test-time classifier adjustment for a classifier on dense features.

Author: Yicheng Shen
NetID: shen71
Paper reproduced: Test-Time Adaptation for EEG Foundation Models: A Systematic
    Study under Real-World Distribution Shifts (Lee, Pradeepkumar and Sun,
    MLHC 2026)
Paper link: https://arxiv.org/abs/2604.16926
Method: Test-Time Classifier Adjustment Module for Model-Agnostic Domain
    Generalization (Iwasawa and Matsuo, NeurIPS 2021)

Description:
    A small classifier (LayerNorm, Linear, GELU, Dropout, then a Linear output
    layer) on dense input features, such as embeddings from a frozen EEG
    foundation model. It trains like any PyHealth classifier. After training,
    test-time adaptation can be switched on: the output layer's class
    templates are then replaced by templates built from the test data's own
    features, with the model's predictions as pseudo-labels. No weight is
    changed by gradient descent during adaptation.
"""

import torch
import torch.nn.functional as F
from torch import nn

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel


def _entropy(logits: torch.Tensor) -> torch.Tensor:
    """Entropy of the softmax distribution of each row of ``logits``."""
    return -(logits.softmax(dim=1) * logits.log_softmax(dim=1)).sum(dim=1)


class T3A(BaseModel):
    """Classifier with T3A test-time classifier adjustment.

    The model has two parts. The featurizer maps the concatenated input
    features to a hidden vector ``z`` (LayerNorm, Linear, GELU, Dropout), and
    the classifier is a Linear layer from ``z`` to one logit per class. Each
    row of the classifier's weight is a class template.

    Training is ordinary supervised training with cross-entropy, for example
    with :class:`~pyhealth.trainer.Trainer`. T3A (Iwasawa and Matsuo, NeurIPS
    2021) only acts after :meth:`enable_adaptation`, and only in eval mode. It
    keeps a memory of supports per class, which starts from the classifier's
    weight rows. For each test batch, it:

    1. computes ``z`` and the classifier's logits, and takes the argmax as
       the pseudo-label of each sample;
    2. adds the batch's ``z`` to the memory under those pseudo-labels;
    3. keeps, per class, the ``filter_k`` supports with the lowest entropy
       (``filter_k=-1`` keeps all of them);
    4. builds each class template as the normalized sum of the class's
       normalized supports, and returns ``z`` times the templates as the
       logits.

    The memory carries over from one batch to the next until
    :meth:`reset_adaptation`, so the order of the test batches matters. No
    parameter is updated during adaptation. If a class has no support in the
    memory, its template is zero and its logit is 0 for every sample, as in
    the original method.

    Only multiclass labels are supported. Every input feature must be a dense
    float tensor, such as the output of the ``"tensor"`` processor. Features
    are flattened per sample and concatenated.

    Args:
        dataset: the dataset to train the model. It sets the input features,
            the input width and the number of classes.
        hidden_dim: width of the hidden vector ``z``. Default is 128.
        dropout: dropout rate in the featurizer. Default is 0.1.
        filter_k: number of lowest-entropy supports kept per class during
            adaptation; -1 keeps all supports. Default is 20, the value used
            by Lee et al. (2026). With -1 the memory grows by one batch
            (``torch.cat``) on every adapted batch, which is correct but
            slow on long test streams; call :meth:`reset_adaptation` to
            clear it.

    Examples:
        >>> import torch
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import T3A
        >>> samples = [
        ...     {"patient_id": f"p{i}", "features": torch.randn(8).tolist(),
        ...      "label": i % 3}
        ...     for i in range(12)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema={"features": "tensor"},
        ...     output_schema={"label": "multiclass"},
        ... )
        >>> model = T3A(dataset=dataset, hidden_dim=16, filter_k=5)
        >>> batch = next(iter(get_dataloader(dataset, batch_size=4)))
        >>> model(**batch)["y_prob"].shape
        torch.Size([4, 3])
        >>> model.eval()  # doctest: +ELLIPSIS
        T3A(...)
        >>> model.enable_adaptation()
        >>> with torch.no_grad():
        ...     adapted = model(**batch)
        >>> adapted["logit"].shape
        torch.Size([4, 3])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        filter_k: int = 20,
    ) -> None:
        super().__init__(dataset)
        if len(self.label_keys) != 1:
            raise ValueError("T3A supports exactly one label key.")
        if self.label_processor.mode != "multiclass":
            raise ValueError(
                "T3A supports multiclass labels only, got "
                f"{self.label_processor.mode!r}."
            )
        if filter_k == 0 or filter_k < -1:
            raise ValueError("filter_k must be a positive integer or -1.")
        self.label_key = self.label_keys[0]
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.filter_k = filter_k
        self.input_dim = self._infer_input_dim(dataset)
        self.n_classes = self.label_processor.output_size()

        self.featurizer = nn.Sequential(
            nn.LayerNorm(self.input_dim),
            nn.Linear(self.input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden_dim, self.n_classes)

        self._adapting = False
        self._supports: torch.Tensor | None = None
        self._pseudo_labels: torch.Tensor | None = None
        self._entropies: torch.Tensor | None = None

    def _infer_input_dim(self, dataset: SampleDataset) -> int:
        """Width of the concatenated, flattened input features.

        Reads the first processed sample of the dataset.

        Args:
            dataset: the dataset the model is built on.

        Returns:
            The number of input values per sample.

        Raises:
            ValueError: if the dataset is empty or a feature is not a dense
                float tensor.
        """
        for sample in dataset:
            width = 0
            for key in self.feature_keys:
                value = torch.as_tensor(sample[key])
                if not torch.is_floating_point(value):
                    raise ValueError(
                        f"T3A needs dense float features; {key!r} is "
                        f"{value.dtype}. Use the 'tensor' processor."
                    )
                width += value.numel()
            return width
        raise ValueError("T3A needs a non-empty dataset to infer its input size.")

    def _inputs(self, kwargs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Concatenates the input features of a batch.

        Args:
            kwargs: the batch, keyed by feature name.

        Returns:
            A float tensor of shape (batch_size, input_dim).
        """
        parts = []
        for key in self.feature_keys:
            x = torch.as_tensor(kwargs[key], device=self.device).float()
            parts.append(x.reshape(x.shape[0], -1))
        return torch.cat(parts, dim=1)

    @property
    def is_adapting(self) -> bool:
        """Whether T3A adaptation is on (it acts in eval mode only)."""
        return self._adapting

    @property
    def num_supports(self) -> int:
        """Number of supports in the adaptation memory (0 before the first
        adapted batch)."""
        return 0 if self._supports is None else int(self._supports.shape[0])

    def enable_adaptation(self, reset: bool = True) -> None:
        """Switches T3A adaptation on for later forward passes in eval mode.

        Args:
            reset: whether to clear the memory first, so adaptation starts
                again from the classifier's weight rows. Default is True.
        """
        if reset:
            self.reset_adaptation()
        self._adapting = True

    def disable_adaptation(self) -> None:
        """Switches T3A adaptation off; the memory is kept until a reset."""
        self._adapting = False

    def reset_adaptation(self) -> None:
        """Clears the memory. The next adapted batch starts it again from the
        classifier's current weight rows."""
        self._supports = None
        self._pseudo_labels = None
        self._entropies = None

    @torch.no_grad()
    def _init_memory(self) -> None:
        """Starts the memory with the classifier's weight rows as supports,
        each labeled by the class the classifier assigns to it."""
        weights = self.classifier.weight.detach().clone()
        logits = self.classifier(weights)
        self._supports = weights
        self._pseudo_labels = logits.argmax(dim=1)
        self._entropies = _entropy(logits)

    @torch.no_grad()
    def _select(self) -> None:
        """Keeps the ``filter_k`` lowest-entropy supports of each class."""
        if self.filter_k == -1:
            return
        keep = []
        for k in range(self.n_classes):
            idx = torch.nonzero(self._pseudo_labels == k).squeeze(1)
            order = torch.argsort(self._entropies[idx])
            keep.append(idx[order][: self.filter_k])
        keep_idx = torch.cat(keep)
        self._supports = self._supports[keep_idx]
        self._pseudo_labels = self._pseudo_labels[keep_idx]
        self._entropies = self._entropies[keep_idx]

    @torch.no_grad()
    def _adjusted_logits(self, z: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """Adds a batch to the memory and scores it with the new templates.

        Args:
            z: hidden vectors of the batch, shape (batch_size, hidden_dim).
            logits: the classifier's logits for the batch, shape
                (batch_size, n_classes); their argmax is the pseudo-label.

        Returns:
            The adjusted logits, shape (batch_size, n_classes).
        """
        if self._supports is None:
            self._init_memory()
        self._supports = torch.cat([self._supports, z])
        self._pseudo_labels = torch.cat([self._pseudo_labels, logits.argmax(dim=1)])
        self._entropies = torch.cat([self._entropies, _entropy(logits)])
        self._select()
        one_hot = F.one_hot(self._pseudo_labels, self.n_classes).to(z.dtype)
        supports = F.normalize(self._supports, dim=1)
        templates = F.normalize(supports.T @ one_hot, dim=0)
        return z @ templates

    def forward(self, **kwargs: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward pass.

        In training mode, or when adaptation is off, this is the plain
        classifier. In eval mode with adaptation on, the batch first updates
        the T3A memory and is then scored with the adjusted templates.

        Args:
            **kwargs: the batch. It must hold every feature key; the label key
                and ``embed=True`` are optional.

        Returns:
            A dictionary with:
                logit: logits, shape (batch_size, n_classes).
                y_prob: class probabilities (softmax of the logits).
                loss: cross-entropy loss, if the label key is in the batch.
                y_true: the labels, if the label key is in the batch.
                embed: the hidden vectors ``z``, if ``embed=True``.
        """
        x = self._inputs(kwargs)
        z = self.featurizer(x)
        logits = self.classifier(z)
        if self._adapting and not self.training:
            logits = self._adjusted_logits(z.detach(), logits.detach())
        results = {
            "logit": logits,
            "y_prob": self.label_processor.activation(logits),
        }
        if self.label_key in kwargs:
            y_true = torch.as_tensor(kwargs[self.label_key]).to(self.device)
            results["loss"] = self.label_processor.loss(logits, y_true)
            results["y_true"] = y_true
        if kwargs.get("embed", False):
            results["embed"] = z
        return results
