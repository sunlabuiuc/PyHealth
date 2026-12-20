# Anish Cheraku (cheraku2) and Dev A. Patel (devap3)
# Agarwal et al., Representing visual classification as a linear combination of words
# https://proceedings.mlr.press/v225/agarwal23a.html
"""A linear classifier and global word explanations for frozen CLIP features."""

from inspect import signature
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LinearRegression, LogisticRegression
from torch import nn

from pyhealth.datasets import SampleDataset

from .base_model import BaseModel


class CLIPWordProbe(BaseModel):
    """Approximate a binary image classifier with a dictionary of text vectors.

    Use paired image and text encoders from the same frozen model. Changing
    the dictionary only changes the explanation. Signed word weights describe
    the decision boundary globally and do not establish causal effects.

    Args:
        dataset: Processed samples with a single embedding vector per
            image and a binary malignant target.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> from pyhealth.models import CLIPWordProbe
        >>> import torch
        >>> data = [{"patient_id": str(i), "embedding": [i, 1-i],
        ...          "malignant": i} for i in (0, 1)]
        >>> ds = create_sample_dataset(samples=data,
        ...     input_schema={"embedding": "tensor"},
        ...     output_schema={"malignant": "binary"})
        >>> model = CLIPWordProbe(ds)
        >>> x = torch.tensor([[0., 1.], [1., 0.]])
        >>> clf = model.fit_probe(x, torch.tensor([0, 1]))
        >>> weights, cosine = model.explain(torch.eye(2))
        >>> weights.shape
        (2,)
    """

    def __init__(self, dataset: SampleDataset) -> None:
        super().__init__(dataset)
        if (
            self.feature_keys != ["embedding"]
            or self.label_keys != ["malignant"]
            or self.mode != "binary"
        ):
            raise ValueError("Expected embedding inputs and binary malignant labels.")
        width = dataset.input_processors["embedding"].size()
        if not width:
            raise ValueError("The embedding processor must have a fitted width.")
        self.head = nn.Linear(width, 1, bias=False)

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        """Validate a matrix and match the linear layer's device and dtype."""
        x = torch.as_tensor(x).to(self.head.weight)
        if x.ndim != 2 or x.shape[1] != self.head.in_features or not len(x):
            raise ValueError(
                f"Expected a nonempty matrix of width {self.head.in_features}."
            )
        if not torch.isfinite(x).all():
            raise ValueError("Features must be finite.")
        return x

    def forward(
        self,
        embedding: torch.Tensor,
        malignant: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Score images and optionally compute binary cross-entropy.

        Args:
            embedding: Frozen image features of shape (batch, width).
            malignant: Optional targets of shape (batch,) or (batch, 1).
            **kwargs: Extra metadata such as patient IDs.

        Returns:
            Logits and probabilities of shape (batch, 1), plus targets
            and scalar loss when labels are present.
        """
        logits = self.head(self._features(embedding))
        output = {"logit": logits, "y_prob": self.label_processor.activation(logits)}
        if malignant is not None:
            y = torch.as_tensor(malignant).to(logits)
            if y.shape not in (logits.shape, logits.shape[:1]) or not torch.all(
                (y == 0) | (y == 1)
            ):
                raise ValueError("Provide one binary target per image.")
            y = y.reshape_as(logits)
            output.update(y_true=y, loss=self.label_processor.loss(logits, y))
        return output

    @torch.no_grad()
    def fit_probe(
        self, embedding: torch.Tensor, malignant: torch.Tensor, c: float = 1.0
    ) -> LogisticRegression:
        """Fit a regularized logistic regression and copy its weights to PyTorch.

        Args:
            embedding: Training image matrix.
            malignant: Binary training labels containing both classes.
            c: Positive inverse regularization strength.

        Returns:
            Fitted scikit-learn estimator for numerical comparison.
        """
        x = self._features(embedding).cpu().double().numpy()
        y = torch.as_tensor(malignant).detach().cpu().numpy()
        if y.shape not in ((len(x),), (len(x), 1)) or set(y.ravel()) != {0, 1}:
            raise ValueError("Expected one label per image and both binary classes.")
        if not np.isfinite(c) or c <= 0:
            raise ValueError("c must be finite and positive.")
        # scikit-learn 1.10 introduced alpha and deprecated C.
        penalty = (
            {"alpha": 1 / c}
            if "alpha" in signature(LogisticRegression).parameters
            else {"C": c}
        )
        fit = LogisticRegression(
            fit_intercept=False, max_iter=1000, random_state=0, **penalty
        )
        fit.fit(x, y.ravel())
        self.head.weight.copy_(torch.as_tensor(fit.coef_))
        return fit

    @torch.no_grad()
    def explain(self, text: torch.Tensor) -> tuple[np.ndarray, float]:
        """Project the classifier onto the span of the word vectors.

        Args:
            text: Matrix of shape (words, width), in dictionary order.

        Returns:
            Signed least-squares coefficients and cosine similarity of the
            projection to the classifier. A zero projection has score zero.
        """
        words = self._features(text).cpu().double().numpy()
        w = self.head.weight.detach().cpu().double().numpy().ravel()
        if not np.linalg.norm(w):
            raise ValueError("A zero classifier has no direction to explain.")
        weights = np.linalg.lstsq(words.T, w, rcond=None)[0]
        projected = weights @ words
        # Orthogonality of the residual makes this ratio equal to cosine.
        return weights, float(np.linalg.norm(projected) / np.linalg.norm(w))

    @torch.no_grad()
    def prototype_scores(
        self, embedding: torch.Tensor, text: torch.Tensor
    ) -> np.ndarray:
        """Compute residual image-word similarities on the training set.

        Args:
            embedding: Training image matrix. Exclude held-out images.
            text: At least two word vectors in the same feature space.

        Returns:
            Image-by-word residuals. Higher values indicate stronger matches
            than the other words predict. The nuisance regression has a bias.
        """
        x = self._features(embedding).cpu().double().numpy()
        words = self._features(text).cpu().double().numpy()
        if len(words) < 2 or len(x) <= len(words):
            raise ValueError("Use at least two words and more images than words.")
        scores = x @ words.T
        residual = np.empty_like(scores)
        for j, column in enumerate(scores.T):
            others = np.delete(scores, j, axis=1)
            fit = LinearRegression().fit(others, column)
            residual[:, j] = column - fit.predict(others)
        return residual
