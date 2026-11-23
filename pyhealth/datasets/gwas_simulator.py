"""Causal simulator for ML-assisted (proxy-phenotype) GWAS.

Authors:
    Habib Ezimokhai (GT username: <fill in>)
    Tawheed Makhdoomi (GT username: <fill in>)

Paper being reproduced:
    Mukherjee et al. (2025), "Causal considerations can determine the utility
    of machine learning assisted GWAS". Proceedings of the Sixth Conference on
    Health, Inference, and Learning (CHIL), PMLR volume 287, pages 179-193.
    Link: https://proceedings.mlr.press/v287/mukherjee25a.html

Description:
    An independent reimplementation of the paper's simulation framework,
    written from the paper's description (not copied from the authors' code).
    It generates genotypes, biomarkers (B) and a target phenotype (P) under
    four causal architectures:

    ============================  ==========================================
    ``upstream``                  genotype -> B -> P
    ``upstream_direct``           genotype -> B -> P, and genotype -> P
    ``downstream``                genotype -> P -> B
    ``downstream_direct``         genotype -> P -> B, and genotype -> B
    ============================  ==========================================

    Because the data is simulated, we know exactly which variants are causal
    for P. That lets us score a GWAS run on a model-imputed phenotype.
"""

from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple

import numpy as np

SCENARIOS: Tuple[str, ...] = (
    "upstream",
    "upstream_direct",
    "downstream",
    "downstream_direct",
)


@dataclass
class SimConfig:
    """Settings of the generative model.

    Attributes:
        scenario: One of ``SCENARIOS``.
        n_variants: Number of independent common variants.
        n_labeled: People whose target phenotype is measured. The proxy
            model is trained on them.
        n_unlabeled: People with biomarkers only. The proxy GWAS runs on them.
        n_biomarkers: Number of biomarkers.
        n_causal: Variants on the main causal path. In upstream scenarios
            each one affects every biomarker (with its own random effect on
            each); in downstream scenarios each one affects the target.
        n_extra: Variants on the bypass path. In ``upstream_direct`` these
            affect the target directly. In ``downstream_direct`` every
            biomarker gets its own random set of ``n_extra`` variants that
            affect it directly (the union is the bypass set). Ignored in the
            other two scenarios.
        maf: Allele frequency shared by all variants (the authors' code uses
            0.25). ``None`` draws a different frequency per variant from
            0.05-0.5.
        h2_b: Share of each biomarker's variance that is genetic (upstream).
        h2_p: Share of the target's variance that is genetic (downstream).
        r2_med: Share of the target's variance carried by the biomarkers
            (upstream).
        r2_dir: Share of the target's variance from direct genetic effects
            (``upstream_direct``).
        r2_pb: Share of each biomarker's variance carried by the target
            (downstream).
        r2_bypass: Share of each biomarker's variance from bypass genetic
            effects (``downstream_direct``).
        env_shared: Fraction of every noise term that is one shared
            environmental factor. It correlates B and P without any genetic
            link, so that part of the correlation cannot transfer to GWAS.

    Examples:
        >>> config = SimConfig(scenario="upstream_direct", n_variants=80)
        >>> config.n_causal
        50
    """

    scenario: str = "upstream"
    n_variants: int = 100
    n_labeled: int = 5000
    n_unlabeled: int = 20000
    n_biomarkers: int = 5
    n_causal: int = 50
    n_extra: int = 25
    maf: Optional[float] = 0.25
    h2_b: float = 0.5
    h2_p: float = 0.5
    r2_med: float = 0.6
    r2_dir: float = 0.2
    r2_pb: float = 0.5
    r2_bypass: float = 0.2
    env_shared: float = 0.5

    def __post_init__(self) -> None:
        """Checks that the settings make sense."""
        if self.scenario not in SCENARIOS:
            raise ValueError(
                f"scenario must be one of {SCENARIOS}, got '{self.scenario}'"
            )
        if self.n_labeled < 2 or self.n_unlabeled < 2:
            raise ValueError("n_labeled and n_unlabeled must both be >= 2")
        if self.n_biomarkers < 1:
            raise ValueError("n_biomarkers must be >= 1")
        if self.n_causal + self.n_extra > self.n_variants:
            raise ValueError("n_causal + n_extra cannot exceed n_variants")
        if self.maf is not None and not 0.0 < self.maf < 1.0:
            raise ValueError("maf must be strictly between 0 and 1, or None")
        for name in ("h2_b", "h2_p", "env_shared"):
            if not 0.0 <= getattr(self, name) < 1.0:
                raise ValueError(f"{name} must be in [0, 1)")
        if self.r2_med + self.r2_dir >= 1.0:
            raise ValueError("r2_med + r2_dir must be below 1")
        if self.r2_pb + self.r2_bypass >= 1.0:
            raise ValueError("r2_pb + r2_bypass must be below 1")

    def to_dict(self) -> Dict[str, object]:
        """Returns the settings as a plain dict (for saving as JSON)."""
        return asdict(self)


@dataclass
class SimData:
    """One simulated cohort, with the ground truth.

    The first ``config.n_labeled`` rows are the labelled people and the
    remaining rows are the unlabelled people.

    Attributes:
        config: The settings used.
        genotypes: Allele counts (0, 1 or 2), shape ``(n, n_variants)``.
        biomarkers: Shape ``(n, n_biomarkers)``.
        phenotype: True target phenotype, shape ``(n,)``. Known for everyone
            in a simulation, but a real study only has it for the labelled.
        causal_target: ``(n_variants,)`` bool, True if the variant is causal
            for the target phenotype.
        causal_biomarker: ``(n_variants,)`` bool, True if the variant is
            causal for at least one biomarker.
        mediated: ``(n_variants,)`` bool, True if the variant is causal for
            the target and acts through the biomarkers (upstream only).
        bypass: ``(n_variants,)`` bool, True if the variant changes a
            biomarker but is NOT causal for the target (downstream_direct).
    """

    config: SimConfig
    genotypes: np.ndarray
    biomarkers: np.ndarray
    phenotype: np.ndarray
    causal_target: np.ndarray
    causal_biomarker: np.ndarray
    mediated: np.ndarray
    bypass: np.ndarray


def _zscore(x: np.ndarray) -> np.ndarray:
    """Rescales to mean 0 and standard deviation 1 (all zeros if constant)."""
    spread = x.std()
    if spread == 0:
        return np.zeros_like(x, dtype=float)
    return (x - x.mean()) / spread


def _genetic_value(
    std_geno: np.ndarray, variants: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Adds up random effects of the chosen variants into one score per person.

    Args:
        std_geno: Standardised genotypes, shape ``(n, n_variants)``.
        variants: Indices of the variants that have an effect.
        rng: Random number generator.

    Returns:
        Array of shape ``(n,)``. All zeros if ``variants`` is empty.
    """
    if len(variants) == 0:
        return np.zeros(std_geno.shape[0])
    effects = rng.standard_normal(len(variants))
    return std_geno[:, variants] @ effects


def simulate(config: SimConfig, seed: int = 0) -> SimData:
    """Draws one cohort from the generative model.

    Args:
        config: The model settings.
        seed: Random seed. Same config and seed always give the same data.

    Returns:
        A :class:`SimData` with genotypes, biomarkers, phenotype and the
        ground-truth causal labels.

    Examples:
        >>> data = simulate(SimConfig(n_variants=30, n_causal=6, n_extra=3,
        ...                           n_labeled=50, n_unlabeled=100), seed=1)
        >>> data.genotypes.shape
        (150, 30)
    """
    rng = np.random.default_rng(seed)
    n = config.n_labeled + config.n_unlabeled
    m = config.n_variants

    # Genotypes. Standardise them so every variant's effect is on one scale.
    if config.maf is None:
        freq = rng.uniform(0.05, 0.5, size=m)
    else:
        freq = np.full(m, config.maf)
    genotypes = rng.binomial(2, freq, size=(n, m))
    std_geno = (genotypes - 2 * freq) / np.sqrt(2 * freq * (1 - freq))

    # Randomly pick the main causal variants; the rest can only ever be used
    # for the bypass path.
    order = rng.permutation(m)
    main_variants = order[: config.n_causal]
    other_variants = order[config.n_causal :]

    # One environmental factor shared by B and P (not genetic).
    shared_env = rng.standard_normal(n)

    def noise() -> np.ndarray:
        own = rng.standard_normal(n)
        return (
            np.sqrt(config.env_shared) * shared_env
            + np.sqrt(1 - config.env_shared) * own
        )

    if config.scenario.startswith("upstream"):
        biomarkers, phenotype, extra = _simulate_upstream(
            config, std_geno, main_variants, other_variants, noise, rng
        )
    else:
        biomarkers, phenotype, extra = _simulate_downstream(
            config, std_geno, main_variants, other_variants, noise, rng
        )

    # Ground truth labels.
    causal_target = np.zeros(m, dtype=bool)
    causal_biomarker = np.zeros(m, dtype=bool)
    mediated = np.zeros(m, dtype=bool)
    bypass = np.zeros(m, dtype=bool)
    causal_target[main_variants] = True
    causal_biomarker[main_variants] = True
    if config.scenario.startswith("upstream"):
        mediated[main_variants] = True
    if config.scenario == "upstream_direct":
        causal_target[extra] = True  # direct effect on P only
    if config.scenario == "downstream_direct":
        causal_biomarker[extra] = True
        bypass[extra] = True  # affects B but not P

    return SimData(
        config=config,
        genotypes=genotypes.astype(np.int8),
        biomarkers=biomarkers,
        phenotype=phenotype,
        causal_target=causal_target,
        causal_biomarker=causal_biomarker,
        mediated=mediated,
        bypass=bypass,
    )


def _simulate_upstream(
    config: SimConfig,
    std_geno: np.ndarray,
    main_variants: np.ndarray,
    other_variants: np.ndarray,
    noise,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Genotype -> biomarkers -> target (plus optional direct effect on P).

    Returns:
        ``(biomarkers, phenotype, extra_variants)`` where ``extra_variants``
        are the variants acting directly on P (empty unless
        ``upstream_direct``).
    """
    n = std_geno.shape[0]
    k = config.n_biomarkers

    # Every main causal variant has its own random effect on every biomarker.
    biomarkers = np.empty((n, k))
    for j in range(k):
        genetic = _genetic_value(std_geno, main_variants, rng)
        biomarkers[:, j] = (
            np.sqrt(config.h2_b) * _zscore(genetic)
            + np.sqrt(1 - config.h2_b) * noise()
        )

    # The target adds up the (standardised) biomarkers with equal weight, plus
    # noise, plus (in upstream_direct) a genetic effect that skips them.
    if config.scenario == "upstream_direct":
        extra = other_variants[: config.n_extra]
        r2_dir = config.r2_dir
    else:
        extra = other_variants[:0]
        r2_dir = 0.0
    direct = _zscore(_genetic_value(std_geno, extra, rng))
    from_biomarkers = sum(_zscore(biomarkers[:, j]) for j in range(k))
    phenotype = (
        np.sqrt(config.r2_med) * _zscore(from_biomarkers)
        + np.sqrt(r2_dir) * direct
        + np.sqrt(1 - config.r2_med - r2_dir) * noise()
    )
    return biomarkers, phenotype, extra


def _simulate_downstream(
    config: SimConfig,
    std_geno: np.ndarray,
    main_variants: np.ndarray,
    other_variants: np.ndarray,
    noise,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Genotype -> target -> biomarkers (plus optional direct effect on B).

    Returns:
        ``(biomarkers, phenotype, extra_variants)`` where ``extra_variants``
        are all variants acting directly on some biomarker (empty unless
        ``downstream_direct``).
    """
    n = std_geno.shape[0]
    k = config.n_biomarkers

    genetic = _genetic_value(std_geno, main_variants, rng)
    phenotype = (
        np.sqrt(config.h2_p) * _zscore(genetic)
        + np.sqrt(1 - config.h2_p) * noise()
    )

    # Each biomarker is driven by the target. In downstream_direct, each
    # biomarker also gets its own random bypass variants that never touch P.
    r2_bypass = config.r2_bypass if config.scenario == "downstream_direct" else 0.0
    biomarkers = np.empty((n, k))
    bypass_sets = []
    for j in range(k):
        if config.scenario == "downstream_direct":
            chosen = rng.choice(other_variants, size=config.n_extra, replace=False)
        else:
            chosen = other_variants[:0]
        bypass_sets.append(chosen)
        direct = _zscore(_genetic_value(std_geno, chosen, rng))
        biomarkers[:, j] = (
            np.sqrt(config.r2_pb) * _zscore(phenotype)
            + np.sqrt(r2_bypass) * direct
            + np.sqrt(1 - config.r2_pb - r2_bypass) * noise()
        )
    extra = np.unique(np.concatenate(bypass_sets))
    return biomarkers, phenotype, extra
