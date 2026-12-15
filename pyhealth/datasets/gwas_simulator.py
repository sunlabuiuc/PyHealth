"""Causal simulator for ML-assisted (proxy-phenotype) GWAS.

Authors:
    Tawheed Makhdoomi - tmakhdoomi3
    Habib Ezimokhai - hezimokhai6

Paper being reproduced:
    Mukherjee et al. (2025), "Causal considerations can determine the utility
    of machine learning assisted GWAS". Proceedings of the Sixth Conference on
    Health, Inference, and Learning (CHIL), PMLR volume 287, pages 179-193.

Paper Link: https://proceedings.mlr.press/v287/mukherjee25a.html

Authors' simulation code (used as the reference for the settings below):
    https://github.com/insitro/causal_considerations_ml_assisted_gwas

Description:
    A reimplementation of the paper's simulation framework. The data-generating
    recipe and the default settings follow the authors' public notebooks and
    ``sim_framework.py`` as closely as possible. It generates genotypes,
    biomarkers (B) and a target phenotype (P) under five causal
    architectures:

    ``upstream``                  genotype -> B -> P
    ``upstream_direct``           genotype -> B -> P, and genotype -> P
    ``downstream``                genotype -> P -> B
    ``downstream_direct``         genotype -> P -> B, and genotype -> B
    ``downstream_mixed``          as ``downstream_direct``, but only some
                                  biomarkers get direct genotype -> B paths

    The first four are the paper's. ``downstream_mixed`` is our extension: it
    gives a model that weighs biomarkers a mix of clean and contaminated ones
    to choose between.

    Because the data is simulated, we know exactly which variants are causal
    for P. That lets us score a GWAS run on a model-imputed phenotype.
"""

from dataclasses import asdict, dataclass

import numpy as np

SCENARIOS: tuple[str, ...] = (
    "upstream",
    "upstream_direct",
    "downstream",
    "downstream_direct",
    "downstream_mixed",
)

# Used when a path has no variants (an empty list of variant indices).
NO_VARIANTS = np.array([], dtype=int)


@dataclass
class SimConfig:
    """Settings of the generative model.

    The defaults are the ones used in the authors' notebooks (25,000 people,
    100 variants, 5 biomarkers, 50 causal variants, 25 direct-effect
    variants, allele frequency 0.25). Everyone is "labeled" by default,
    which matches the authors, who fit the proxy model and run the GWAS on
    the same people. Set ``n_unlabeled`` above zero to get the more realistic
    setting where the proxy is trained on some people and imputed for others.

    Attributes:
        scenario: One of ``SCENARIOS``.
        n_variants: Number of independent common variants.
        n_labeled: People whose target phenotype is measured. The proxy
            model is trained on them.
        n_unlabeled: People with biomarkers only (imputation targets).
        n_biomarkers: Number of biomarkers.
        n_causal: Variants on the main causal path. In upstream scenarios
            each one affects every biomarker (with its own random effect on
            each); in downstream scenarios each one affects the target.
        n_direct: Variants with a direct effect. In ``upstream_direct`` they
            affect the target directly (skipping the biomarkers). In
            ``downstream_direct`` every biomarker gets its own random set of
            ``n_direct`` variants that affect it directly (skipping the
            target). In ``downstream_mixed`` only the first
            ``n_bypass_biomarkers`` biomarkers get them. Ignored in
            ``upstream`` and ``downstream``.
        maf: Allele frequency, the same for every variant.
        effect_variance: Variance of the random effect sizes of the main
            causal variants. Larger values make the trait more heritable.
        direct_variance: Variance of the random effect sizes of the direct
            variants.
        noise_variance: Variance of the environmental noise added to the
            first layer (the biomarkers in upstream scenarios, the target in
            downstream ones).
        correlation: Link strength between the layers. Each input is
            multiplied by this number to build the next layer (the target
            from the biomarkers, or each biomarker from the target).
        min_env_variance: Smallest allowed variance for the noise added to
            the second layer.
        n_bypass_biomarkers: In ``downstream_mixed``, how many biomarkers
            (the first ones) get direct-effect variants; the rest are clean.
            Ignored in the other scenarios.

    Examples:
        >>> config = SimConfig(
        ...     scenario="downstream_mixed", n_variants=40, n_labeled=500,
        ...     n_causal=10, n_direct=5, n_bypass_biomarkers=2,
        ... )
        >>> config.n_biomarkers
        5
    """

    scenario: str = "upstream"
    n_variants: int = 100
    n_labeled: int = 25000
    n_unlabeled: int = 0
    n_biomarkers: int = 5
    n_causal: int = 50
    n_direct: int = 25
    maf: float = 0.25
    effect_variance: float = 0.1
    direct_variance: float = 0.01
    noise_variance: float = 1.0
    correlation: float = 0.31
    min_env_variance: float = 0.001
    n_bypass_biomarkers: int = 2

    def __post_init__(self) -> None:
        """Checks that the settings make sense."""
        if self.scenario not in SCENARIOS:
            raise ValueError(
                f"scenario must be one of {SCENARIOS}, got '{self.scenario}'"
            )
        if self.n_labeled < 2:
            raise ValueError("n_labeled must be >= 2")
        if self.n_unlabeled < 0:
            raise ValueError("n_unlabeled cannot be negative")
        if self.n_biomarkers < 1:
            raise ValueError("n_biomarkers must be >= 1")
        if self.n_causal < 1:
            raise ValueError("n_causal must be >= 1")
        if self.n_direct < 0:
            raise ValueError("n_direct cannot be negative")
        # n_direct is only used in the "_direct" and "_mixed" scenarios.
        uses_direct = self.scenario in (
            "upstream_direct", "downstream_direct", "downstream_mixed"
        )
        if uses_direct and self.n_causal + self.n_direct > self.n_variants:
            raise ValueError("n_causal + n_direct cannot exceed n_variants")
        if not uses_direct and self.n_causal > self.n_variants:
            raise ValueError("n_causal cannot exceed n_variants")
        if not 0.0 < self.maf < 1.0:
            raise ValueError("maf must be strictly between 0 and 1")
        if self.effect_variance <= 0 or self.noise_variance <= 0:
            raise ValueError("effect_variance and noise_variance must be > 0")
        if self.direct_variance < 0 or self.min_env_variance < 0:
            raise ValueError("variances cannot be negative")
        # n_bypass_biomarkers is only used in "downstream_mixed".
        mixed = self.scenario == "downstream_mixed"
        if mixed and not 0 <= self.n_bypass_biomarkers <= self.n_biomarkers:
            raise ValueError("n_bypass_biomarkers must be between 0 and n_biomarkers")
        if not 0.0 < self.correlation < 1.0:
            raise ValueError("correlation must be strictly between 0 and 1")

    def to_dict(self) -> dict[str, object]:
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
            biomarker but is NOT causal for the target (downstream_direct and
            downstream_mixed).

    Examples:
        >>> config = SimConfig(
        ...     scenario="downstream_direct", n_variants=20, n_labeled=500,
        ...     n_causal=5, n_direct=3,
        ... )
        >>> data = simulate(config, seed=0)
        >>> data.genotypes.shape, data.biomarkers.shape
        ((500, 20), (500, 5))
    """

    config: SimConfig
    genotypes: np.ndarray
    biomarkers: np.ndarray
    phenotype: np.ndarray
    causal_target: np.ndarray
    causal_biomarker: np.ndarray
    mediated: np.ndarray
    bypass: np.ndarray


def _standardize(values: np.ndarray) -> np.ndarray:
    """Rescales each column to mean 0 and standard deviation 1."""
    return (values - values.mean(axis=0)) / values.std(axis=0)


def _first_layer(
    config: SimConfig,
    genotypes: np.ndarray,
    n_outputs: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Makes the first layer: variables driven directly by genes plus noise.

    This is the biomarkers in upstream scenarios (``n_outputs`` = number of
    biomarkers) and the target phenotype in downstream ones (``n_outputs`` =
    1). Each main causal variant gets its own random effect on each output.

    Args:
        config: The model settings.
        genotypes: Allele counts, shape ``(n_people, n_variants)``.
        n_outputs: Number of variables to make.
        rng: Random number generator.

    Returns:
        ``(values, causal_variants)``. ``values`` has shape
        ``(n_people, n_outputs)``. ``causal_variants`` holds the indices of
        the main causal variants.
    """
    n_people = genotypes.shape[0]

    # Pick which variants are causal.
    causal = rng.choice(config.n_variants, size=config.n_causal, replace=False)

    # One random effect per causal variant per output (variance effect_variance).
    effects = rng.normal(
        0.0, np.sqrt(config.effect_variance), size=(config.n_causal, n_outputs)
        )

    genetic_part = genotypes[:, causal] @ effects

    # Environmental noise
    noise = rng.normal(
        0.0, np.sqrt(config.noise_variance), size=(n_people, n_outputs)
        )
    return genetic_part + noise, causal


def _second_layer(
    config: SimConfig,
    genotypes: np.ndarray,
    inputs: np.ndarray,
    n_direct: int,
    exclude: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Builds one variable of the second layer from the first layer.

    Following the paper's description, the new variable is made of three
    parts added together:

    1. a signal passed on from the inputs: each input, scaled to standard
       deviation 1, is multiplied by ``correlation``;
    2. an optional direct genetic effect from ``n_direct`` variants that are
       not on the main causal path;
    3. environmental noise, sized so the signal plus noise has a variance of
       about 1 (but never less than ``min_env_variance``).

    Args:
        config: The model settings.
        genotypes: Allele counts, shape ``(n_people, n_variants)``.
        inputs: First-layer variables, shape ``(n_people, n_inputs)``,
            already standardized.
        n_direct: How many variants get a direct effect on the output.
        exclude: Variants that cannot be chosen for the direct effect
            (the main causal variants).
        rng: Random number generator.

    Returns:
        ``(output, direct_variants)``. ``output`` has shape ``(n_people,)``.
    """
    n_people, n_inputs = inputs.shape

    # Part 1: the signal from the inputs. Dividing by each input's standard
    # deviation makes sure every input counts the same, even if it was not
    # perfectly standardized.
    signal = (inputs / inputs.std(axis=0)) @ np.full(n_inputs, config.correlation)

    # Part 3 (drawn before part 2 so the random numbers come out in a fixed
    # order): each input adds correlation**2 to the variance, so the noise
    # fills the gap up to 1.
    signal_variance = n_inputs * config.correlation**2
    noise_variance = max(1.0 - signal_variance, config.min_env_variance)
    noise = rng.normal(0.0, np.sqrt(noise_variance), size=n_people)

    # Part 2: the direct genetic effect, from variants off the main path.
    direct_variants = NO_VARIANTS
    direct_effect = np.zeros(n_people)
    if n_direct > 0:
        candidates = np.setdiff1d(np.arange(config.n_variants), exclude)
        direct_variants = rng.choice(candidates, size=n_direct, replace=False)
        sizes = rng.normal(0.0, np.sqrt(config.direct_variance), size=n_direct)
        direct_effect = genotypes[:, direct_variants] @ sizes

    output = signal + direct_effect + noise
    return output, direct_variants


def simulate(config: SimConfig, seed: int = 0) -> SimData:
    """Draws one cohort from the generative model.

    Args:
        config: The model settings.
        seed: Random seed.

    Returns:
        A :class:`SimData` with genotypes, biomarkers, phenotype and the
        ground-truth causal labels.

    Examples:
        >>> config = SimConfig(
        ...     scenario="downstream_direct", n_variants=20, n_labeled=500,
        ...     n_causal=5, n_direct=3,
        ... )
        >>> data = simulate(config, seed=0)
        >>> int(data.causal_target.sum()), int(data.bypass.sum())
        (5, 8)
    """
    rng = np.random.default_rng(seed)
    n_people = config.n_labeled + config.n_unlabeled
    n_variants = config.n_variants

    # Genotypes: for each person and variant, two coin flips with probability
    # maf of coming up "alternate allele". The count of heads is 0, 1 or 2.
    genotypes = rng.binomial(2, config.maf, size=(n_people, n_variants))

    # Direct effects only exist in the "_direct" and "_mixed" scenarios.
    if config.scenario in ("upstream_direct", "downstream_direct", "downstream_mixed"):
        n_direct = config.n_direct
    else:
        n_direct = 0

    causal_target = np.zeros(n_variants, dtype=bool)
    causal_biomarker = np.zeros(n_variants, dtype=bool)
    mediated = np.zeros(n_variants, dtype=bool)
    bypass = np.zeros(n_variants, dtype=bool)

    if config.scenario in ("upstream", "upstream_direct"):
        # Genes > biomarkers > phenotype (plus a direct path to P).
        biomarkers_raw, causal = _first_layer(
            config, genotypes, config.n_biomarkers, rng
        )
        biomarkers = _standardize(biomarkers_raw)

        phenotype, direct_variants = _second_layer(
            config, genotypes, biomarkers, n_direct, causal, rng
        )
        causal_target[causal] = True
        causal_target[direct_variants] = True  # direct effect on P
        causal_biomarker[causal] = True
        mediated[causal] = True
    else:
        # Genes > phenotype > biomarkers (plus a direct path to each B).
        phenotype_raw, causal = _first_layer(config, genotypes, 1, rng)
        phenotype_column = _standardize(phenotype_raw)
        biomarkers = np.zeros((n_people, config.n_biomarkers))
        causal_target[causal] = True
        causal_biomarker[causal] = True
        for j in range(config.n_biomarkers):
            # Every biomarker draws its own random direct-effect variants
            # (in downstream_mixed, only the first n_bypass_biomarkers do).
            n_direct_j = n_direct
            mixed = config.scenario == "downstream_mixed"
            if mixed and j >= config.n_bypass_biomarkers:
                n_direct_j = 0
            biomarkers[:, j], direct_variants = _second_layer(
                config, genotypes, phenotype_column, n_direct_j, causal, rng
            )
            causal_biomarker[direct_variants] = True
            bypass[direct_variants] = True  # affects B but not P
        phenotype = phenotype_column[:, 0]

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
