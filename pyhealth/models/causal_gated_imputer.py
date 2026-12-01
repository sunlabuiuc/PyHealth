"""Causal gated imputer for ML-assisted GWAS.

Authors:
    Tawheed Makhdoomi - tmakhdoomi3
    Habib Ezimokhai - hezimokhai6

Paper being reproduced:
    Mukherjee et al. (2025), "Causal considerations can determine the utility
    of machine learning assisted GWAS". CHIL 2025, PMLR volume 287.
    Link: https://proceedings.mlr.press/v287/mukherjee25a.html

Description:
    The paper shows that a GWAS on a phenotype imputed from biomarkers finds
    false genes when some biomarkers are moved by "bypass" variants (variants
    that change a biomarker but not the phenotype). This model predicts the
    phenotype with one 0-to-1 dial per biomarker followed by a linear layer,
    and adds a training penalty that stops the prediction from following
    suspected bypass variants.

    Safeguard: the penalty can only move weight between biomarkers, so it
    needs at least one clean biomarker. If none looks clean, the model turns
    the penalty off and warns. "Clean" is judged relative to the most
    contaminated biomarker, so in a world with no real bypass genes a few
    chance suspects can also switch the penalty off. That is harmless there,
    since there is nothing to remove.
"""

import warnings

import numpy as np
import torch
from scipy import stats
from torch import nn

from pyhealth.datasets import SampleDataset

from .base_model import BaseModel


def _association_pvalues(genotypes: np.ndarray, y: np.ndarray) -> np.ndarray:
    """P-value of a simple regression of ``y`` on each genotype column.

    Kept inside the model so it does not depend on the metrics module. A
    column (or ``y``) that never changes gets p-value 1.0.
    """
    pvalues = np.ones(genotypes.shape[1])
    if np.std(y) == 0:
        return pvalues
    for j in range(genotypes.shape[1]):
        if np.std(genotypes[:, j]) > 0:
            pvalues[j] = stats.linregress(genotypes[:, j], y).pvalue
    return pvalues


class CausalGatedImputer(BaseModel):
    """Gate (one dial per biomarker) + linear layer, with a bypass penalty.

    Loss = MSE + ``penalty_weight`` x penalty, where the penalty is how
    strongly the prediction follows the suspected bypass variants. With no
    ``load``/``cov`` or ``penalty_weight=0`` it is a plain gated regressor.

    Args:
        dataset: SampleDataset with one "tensor" input (biomarkers) and one
            "regression" output (phenotype), e.g. from PhenotypeImputation.
        load: First output of :meth:`bypass_table`. None turns the penalty off.
        cov: Second output of :meth:`bypass_table`.
        penalty_weight: How much the penalty counts. 0 turns it off.

    Attributes:
        all_contaminated: True when no biomarker looks clean (the safeguard
            then sets ``penalty_weight`` to 0).

    Raises:
        ValueError: If the output is not regression, ``penalty_weight`` is
            negative, only one of ``load`` and ``cov`` is given, or the
            tables are not (biomarkers, biomarkers).

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> from pyhealth.models import CausalGatedImputer
        >>> samples = [
        ...     {"patient_id": "p0", "biomarkers": [0.1, 1.2, -0.3],
        ...      "phenotype": 0.5},
        ...     {"patient_id": "p1", "biomarkers": [1.0, -0.4, 0.8],
        ...      "phenotype": 1.5},
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema={"biomarkers": "tensor"},
        ...     output_schema={"phenotype": "regression"},
        ... )
        >>> model = CausalGatedImputer(dataset)
        >>> model.gate_logits.shape
        torch.Size([3])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        load: np.ndarray | None = None,
        cov: np.ndarray | None = None,
        penalty_weight: float = 10.0,
    ) -> None:
        super().__init__(dataset=dataset)
        if self.mode != "regression":
            raise ValueError(f"needs a regression output, got {self.mode}")
        if penalty_weight < 0:
            raise ValueError("penalty_weight cannot be negative")

        self.feature_key = self.feature_keys[0]
        self.label_key = self.label_keys[0]
        self.penalty_weight = float(penalty_weight)
        n = dataset.input_processors[self.feature_key].size()

        # One dial per biomarker; starts at sigmoid(0) = 0.5.
        self.gate_logits = nn.Parameter(torch.zeros(n))
        self.predictor = nn.Linear(n, 1)

        if (load is None) != (cov is None):
            raise ValueError("pass both load and cov, or neither")
        self.use_penalty = load is not None
        self.all_contaminated = False
        if load is not None and cov is not None:
            if load.shape != (n, n):
                raise ValueError(f"load is {load.shape}, need ({n}, {n})")
            if cov.shape != (n, n):
                raise ValueError(f"cov is {cov.shape}, need ({n}, {n})")
            # Buffers: saved with the model and moved to the GPU, not trained.
            self.register_buffer("load", torch.tensor(load, dtype=torch.float32))
            self.register_buffer("cov", torch.tensor(cov, dtype=torch.float32))

            # Safeguard. Contamination = share of a biomarker's variance that
            # comes from suspect genes. Clean = under 10% of the worst one.
            contamination = np.diag(load) / np.diag(cov)
            if contamination.max() > 0:
                clean = contamination < 0.1 * contamination.max()
                self.all_contaminated = not clean.any()
            if self.all_contaminated and self.penalty_weight > 0:
                warnings.warn(
                    "Every biomarker carries bypass contamination, so there is "
                    "no clean biomarker to shift weight onto. The penalty has "
                    "been switched off.",
                    stacklevel=2,
                )
                self.penalty_weight = 0.0

    @staticmethod
    def bypass_table(
        genotypes: np.ndarray,
        biomarkers: np.ndarray,
        phenotype: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Finds suspect bypass variants and builds the penalty's two tables.

        A variant is a suspect if it clearly moves some biomarker (p below
        0.05 / n_variants, tested on everyone) but shows no link to the
        phenotype (p above 0.05, tested on people with a phenotype).

        The 0.05 / n_variants bar corrects for the number of variants only.
        Each variant is tested against every biomarker and its smallest
        p-value is kept, so with many biomarkers a few chance suspects are
        more likely than the bar alone suggests.

        Args:
            genotypes: (people, variants) allele counts.
            biomarkers: (people, biomarkers) values.
            phenotype: (people,) values, NaN where not measured.

        Returns:
            ``(load, cov, suspects)``: two (biomarkers, biomarkers) tables for
            the model, and the indices of the suspect variants.

        Raises:
            ValueError: If fewer than 3 people have a phenotype.

        Examples:
            >>> import numpy as np
            >>> from pyhealth.models import CausalGatedImputer
            >>> rng = np.random.default_rng(0)
            >>> genotypes = rng.binomial(2, 0.3, size=(200, 10)).astype(float)
            >>> biomarkers = rng.normal(size=(200, 3))
            >>> phenotype = rng.normal(size=200)
            >>> phenotype[100:] = np.nan
            >>> load, cov, suspects = CausalGatedImputer.bypass_table(
            ...     genotypes, biomarkers, phenotype
            ... )
            >>> load.shape
            (3, 3)
        """
        n_variants = genotypes.shape[1]
        labeled = ~np.isnan(phenotype)
        if labeled.sum() < 3:
            raise ValueError("need at least 3 people with a phenotype")

        # Test 1 (everyone): smallest p-value of each variant vs any biomarker.
        biomarker_p = np.ones(n_variants)
        for j in range(biomarkers.shape[1]):
            p_j = _association_pvalues(genotypes, biomarkers[:, j])
            biomarker_p = np.minimum(biomarker_p, p_j)
        # Test 2 (labeled people): p-value of each variant vs the phenotype.
        phenotype_p = _association_pvalues(genotypes[labeled], phenotype[labeled])
        suspects = np.where(
            (biomarker_p < 0.05 / n_variants) & (phenotype_p > 0.05)
        )[0]

        # c[u, j] = covariance between standardized suspect u and biomarker j.
        g = genotypes[:, suspects]
        g = (g - g.mean(axis=0)) / g.std(axis=0)
        b = biomarkers - biomarkers.mean(axis=0)
        c = g.T @ b / len(b)

        load = c.T @ c
        # atleast_2d: with one biomarker np.cov returns a single number.
        cov = np.atleast_2d(np.cov(biomarkers, rowvar=False))
        return load, cov, suspects

    def forward(self, **kwargs: torch.Tensor) -> dict[str, torch.Tensor]:
        """Predicts the phenotype for a batch.

        Args:
            **kwargs: The batch: biomarkers, and the phenotype for the loss.

        Returns:
            ``logit`` and ``y_prob`` (the prediction, shape (batch, 1)) and,
            when the phenotype is given, ``loss`` and ``y_true``.
        """
        x = kwargs[self.feature_key].to(self.device).float()
        gates = torch.sigmoid(self.gate_logits)
        y_pred = self.predictor(x * gates)
        results = {"logit": y_pred, "y_prob": y_pred}

        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device)
            loss = self.label_processor.loss(y_pred, y_true)  # MSE

            if self.use_penalty and self.penalty_weight > 0:
                # How much each biomarker really counts: dial x weight.
                v = gates * self.predictor.weight[0]
                penalty = (v @ self.load @ v) / (v @ self.cov @ v + 1e-8)
                loss = loss + self.penalty_weight * penalty

            results["loss"] = loss
            results["y_true"] = y_true
        return results
