from abc import ABC
import logging

import torch
import torch.nn as nn

from ..datasets import SampleDataset
from ..processors import LabelProcessor

logger = logging.getLogger(__name__)


class BaseModel(ABC, nn.Module):
    """Abstract class for PyTorch models.

    Args:
        dataset (SampleDataset): The dataset to train the model. It is used to query certain
            information such as the set of all tokens.
            
    Interpretability
    --------
        To use a model with interpretability methods, the model must implement a method
        `forward_from_embedding` that takes in embeddings as input instead of raw features;
        for the models that already take in dense features as input, this method can simply
        call the existing `forward` method. 
        
        For certain gradient-based interpretability methods (e.g., DeepLIFT), the model must also
        ensure all non-linearity (e.g. ReLU, Sigmoid, Softmax) are using nn.Module versions instead of
        functional versions (e.g., F.relu, F.sigmoid, F.softmax) so that hooks can be registered properly.

    Labels
    --------
        The output processors that are
        :class:`~pyhealth.processors.LabelProcessor` instances define the labels:
        :attr:`label_processors` maps each to its key, and
        :attr:`label_processor` is the one of a single-label model. A model
        takes its output size, activation and default loss from it::

            self.fc = nn.Linear(hidden, self.label_processor.output_size())
            ...
            loss = self.label_processor.loss(logits, y_true)
            y_prob = self.label_processor.activation(logits)

        A model that scores something other than its dataset's label (e.g. a
        reconstruction) overrides :attr:`label_processors`. :attr:`mode` is
        the single label processor's kind, e.g. ``"binary"``, or ``None``.

    Views
    --------
        A task may offer several views of its samples (see
        :class:`~pyhealth.tasks.BaseTask`). A model class lists the view
        names it reads in :attr:`accepted_views`, most preferred first;
        ``dataset.set_task(task, view=TaskView.for_model(MyModel))`` then
        selects a fitting view, and building
        the model on a dataset of another view raises an error that says
        which view to use. An empty tuple means the model does not say: on
        a dataset of a named view it builds, with a warning that names the
        models that read that view.

        Most models predict once per sample. A model that predicts at every
        time step sets :attr:`per_step_output`. A model that declares views
        but not a per-step output refuses per-step (``timeseries_*``) labels
        with an error that names the models that fit; one that declares no
        views is not checked.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> from pyhealth.models import RNN
        >>> from pyhealth.processors import MultiLabelProcessor
        >>> samples = [
        ...     {"patient_id": "p0", "codes": ["a", "b"], "labels": ["x"]},
        ...     {"patient_id": "p1", "codes": ["b"], "labels": ["x", "y"]},
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema={"codes": "sequence"},
        ...     output_schema={"labels": MultiLabelProcessor},
        ... )
        >>> RNN(dataset=dataset).mode
        'multilabel'
    """

    #: View names this model reads, most preferred first; see "Views" above.
    accepted_views: tuple[str, ...] = ()
    #: Whether the model predicts at every time step, as per-step
    #: (``timeseries_*``) labels need; see "Views" above.
    per_step_output: bool = False
    #: A part of other models, built on their dataset (e.g. EmbeddingModel):
    #: not a model a user pairs with a view, so a view is not checked.
    building_block: bool = False

    def __init__(self, dataset: SampleDataset):
        """
        Initializes the BaseModel.

        Args:
            dataset (SampleDataset): The dataset to train the model.
        """
        super(BaseModel, self).__init__()
        type(self).check_view(dataset)
        self.dataset = dataset
        self.feature_keys = []
        self.label_keys = []
        if dataset:
            self.feature_keys = list(dataset.input_schema.keys())
            self.label_keys = list(dataset.output_schema.keys())
        # used to query the device of the model
        self._dummy_param = nn.Parameter(torch.empty(0))

    @classmethod
    def check_view(cls, dataset: SampleDataset) -> None:
        """Raises if this model cannot read ``dataset``'s view or labels.

        ``BaseModel.__init__`` calls it; a model that wraps or converts its
        dataset before calling ``super().__init__`` calls it first, so a wrong
        view gives this error rather than one from the conversion.

        Raises:
            ValueError: If the dataset's view is not in :attr:`accepted_views`,
                or its labels are per time step and a model that declares
                views predicts once per sample (:attr:`per_step_output` is
                False).
        """
        from ..processors import TimeseriesLabelProcessor
        from .utils import models_reading

        name = cls.__name__
        view = getattr(dataset, "view", None)
        accepted = cls.accepted_views
        task = getattr(dataset, "task_name", None)
        if view is not None and view != "custom" and not cls.building_block:
            fitting = ", ".join(models_reading([view])) or "none"
            if not accepted:
                logger.warning(
                    "%s declares no accepted_views, so it is not known to read "
                    "the %r view this dataset was built with; it may fail on "
                    "its inputs. Models that read %r: %s.",
                    name, view, view, fitting,
                )
            elif view not in accepted:
                raise ValueError(
                    f"{name} reads the views "
                    f"{', '.join(repr(v) for v in accepted)}; this dataset was "
                    f"built with the view {view!r}. Build the dataset with "
                    f"dataset.set_task(task, view=TaskView.for_model({name})) "
                    f"to select a view {name} reads, or use a model "
                    f"that reads {view!r}: {fitting}."
                )
        processors = getattr(dataset, "output_processors", None) or {}
        per_step = [
            key
            for key, processor in processors.items()
            if isinstance(processor, TimeseriesLabelProcessor)
        ]
        if per_step and accepted and not cls.per_step_output:
            import pyhealth.models as exported

            fitting = [
                f"{model} (reads "
                f"{', '.join(repr(v) for v in getattr(exported, model).accepted_views)})"
                for model in models_reading(
                    ["jagged", "dense", "tabular", "events", "llm_text"], per_step=True
                )
            ]
            raise ValueError(
                f"{name} makes one prediction per sample, but "
                f"{', '.join(repr(k) for k in per_step)} is labelled per time "
                f"step, which needs a prediction at every step. Models with a "
                f"per-step output: {', '.join(fitting) or 'none'}."
            )

    @property
    def label_processors(self) -> dict[str, LabelProcessor]:
        """The label processors, by output key.

        These are the dataset's output processors that are
        :class:`~pyhealth.processors.LabelProcessor` instances; other output fields
        (e.g. ``"tensor"`` targets of a model with its own loss) are left out.
        """
        dataset = self.__dict__.get("dataset")
        processors = getattr(dataset, "output_processors", None) or {}
        return {
            key: processor
            for key, processor in processors.items()
            if isinstance(processor, LabelProcessor)
        }

    @property
    def label_processor(self) -> LabelProcessor:
        """The label processor of a single-label model.

        Raises:
            ValueError: If the model does not have exactly one label processor.
        """
        processors = self.label_processors
        if len(processors) != 1:
            raise ValueError(
                f"{type(self).__name__} has {len(processors)} label processors "
                f"({', '.join(processors) or 'none'}); label_processor needs "
                "exactly one. Use label_processors."
            )
        return next(iter(processors.values()))

    @property
    def mode(self) -> str | None:
        """The kind of the single label, e.g. ``"binary"``, or ``None``."""
        processors = self.label_processors
        if len(processors) != 1:
            return None
        return next(iter(processors.values())).mode

    def forward(self, 
            **kwargs: torch.Tensor | tuple[torch.Tensor, ...]
        ) -> dict[str, torch.Tensor]:
        """Forward pass of the model.
        
        Args:
            **kwargs: A variable number of keyword arguments representing input features.
                Each keyword argument is a tensor or a tuple of tensors of shape (batch_size, ...).
        
        Returns:
            A dictionary with the following keys:
                logit: a tensor of predicted logits.
                y_prob: a tensor of predicted probabilities.
                loss [optional]: a scalar tensor representing the final loss, if self.label_keys in kwargs.
                y_true [optional]: a tensor representing the true labels, if self.label_keys in kwargs.
        """
        raise NotImplementedError

    @property
    def device(self) -> torch.device:
        """
        Gets the device of the model.

        Returns:
            torch.device: The device on which the model is located.
        """
        return self._dummy_param.device
