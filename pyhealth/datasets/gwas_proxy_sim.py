"""Simulated cohort for ML-assisted (proxy-phenotype) GWAS.

Authors:
    Tawheed Makhdoomi - tmakhdoomi3
    Habib Ezimokhai - hezimokhai6

Paper being reproduced:
    Mukherjee et al. (2025), "Causal considerations can determine the utility
    of machine learning assisted GWAS". CHIL 2025, PMLR volume 287.
    Link: https://proceedings.mlr.press/v287/mukherjee25a.html

Description:
    :class:`GWASProxySimDataset` wraps the simulator in
    :mod:`pyhealth.datasets.gwas_simulator` as a normal PyHealth dataset.
    Nothing needs to be downloaded: pointing it at an empty folder makes it
    simulate a cohort and write the files it needs there.
"""

import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .base_dataset import BaseDataset
from .gwas_simulator import SimConfig, simulate

logger = logging.getLogger(__name__)

# Names of the files written into ``root``.
EVENTS_FILE = "gwas-proxy-sim-pyhealth.csv"  # one row per person (loaded by PyHealth)
GENOTYPES_FILE = "genotypes.npy"  # allele counts, one row per person
TRUTH_FILE = "truth.csv"  # which variants are causal (ground truth)
CONFIG_FILE = "sim_config.json"  # the settings that produced the data

COHORTS = ("labeled", "unlabeled")


class GWASProxySimDataset(BaseDataset):
    """Simulated cohort for studying GWAS on a model-imputed phenotype.

    Each person ("patient") has biomarker values, and a genotype. People in
    the ``labeled`` cohort also have the true target phenotype; people in the
    ``unlabeled`` cohort do not (as in a real study). The idea of the paper
    is: train a model on the labelled people (biomarkers -> phenotype),
    impute the phenotype for the unlabelled people, run GWAS on the imputed
    values, and score the result against the known causal variants. Because
    the data is simulated, the causal variants are known exactly.

    Files written to ``root`` the first time (all small, plain files):

    * ``gwas-proxy-sim-pyhealth.csv``: individual_id, cohort, biomarkers
      (numbers separated by ``;``), phenotype (empty for unlabeled people).
      This is the table PyHealth loads.
    * ``genotypes.npy``: allele counts (0/1/2), one row per person, in the
      same order as the csv.
    * ``truth.csv``: one row per variant, with columns ``variant`` (name),
      ``causal_target`` (affects the phenotype), ``causal_biomarker``
      (affects at least one biomarker), ``mediated`` (affects the phenotype
      through the biomarkers) and ``bypass`` (affects a biomarker but not
      the phenotype). All but ``variant`` are True/False.
    * ``sim_config.json``: the settings and seed used.

    Args:
        root: Folder to read from, or to write the simulated data into. Use a
            new, empty folder for each different simulation.
        config: Simulation settings. Leave as None to reuse the settings
            already saved in ``root``, or to use the defaults if ``root`` is
            empty.
        seed: Random seed used when simulating. Ignored when ``config`` is
            None and ``root`` already holds a simulation: the saved one is
            reused as is.
        dataset_name: Optional name. Defaults to ``"gwas_proxy_sim"``.
        config_path: Optional path to a table-config yaml. Defaults to the
            one shipped in ``pyhealth/datasets/configs``.
        **kwargs: Passed on to :class:`BaseDataset` (``cache_dir``,
            ``num_workers``). ``dev=True`` is not supported: use a smaller
            ``config`` instead.

    Raises:
        ValueError: If ``config`` is given and ``root`` already holds a
            simulation made with different settings or a different seed (to
            avoid mixing them up), or if ``dev=True`` is passed (dev mode
            would keep only some people in the samples while
            :meth:`load_cohort` returns everyone, so the two would not line
            up).

    Examples:
        >>> import tempfile
        >>> from pyhealth.datasets import GWASProxySimDataset
        >>> from pyhealth.datasets.gwas_simulator import SimConfig
        >>> config = SimConfig(
        ...     scenario="downstream", n_variants=20, n_labeled=50,
        ...     n_unlabeled=50, n_causal=5, n_direct=0,
        ... )
        >>> dataset = GWASProxySimDataset(
        ...     root=tempfile.mkdtemp(), config=config, seed=0
        ... )
        >>> dataset.sim_config.scenario
        'downstream'
    """

    def __init__(
        self,
        root: str,
        config: SimConfig | None = None,
        seed: int = 0,
        dataset_name: str | None = None,
        config_path: str | None = None,
        **kwargs,
    ) -> None:
        if config_path is None:
            config_path = Path(__file__).parent / "configs" / "gwas_proxy_sim.yaml"
        if kwargs.get("dev"):
            raise ValueError("dev=True is not supported; use a smaller config")

        self.sim_config = self.prepare_data(root, config, seed)

        super().__init__(
            root=root,
            tables=["individuals"],
            dataset_name=dataset_name or "gwas_proxy_sim",
            config_path=str(config_path),
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Creating the files
    # ------------------------------------------------------------------
    @staticmethod
    def prepare_data(
        root: str, config: SimConfig | None = None, seed: int = 0
    ) -> SimConfig:
        """Simulates a cohort into ``root`` unless one is already there.

        Args:
            root: Folder to write into (created if missing).
            config: Settings to simulate with, or None (see class docs).
            seed: Random seed. Ignored when ``config`` is None and ``root``
                already holds a simulation.

        Returns:
            The settings that the data in ``root`` was simulated with.

        Raises:
            ValueError: If ``config`` is given and ``root`` holds a
                simulation with other settings or another seed.
        """
        os.makedirs(root, exist_ok=True)
        events_path = os.path.join(root, EVENTS_FILE)
        config_file = os.path.join(root, CONFIG_FILE)

        if os.path.exists(events_path):
            saved = GWASProxySimDataset._read_saved_config(config_file)
            saved_seed = GWASProxySimDataset._read_saved_seed(config_file)
            # Reusing the folder is only safe if it holds the same simulation:
            # same settings and same seed. Otherwise the caller would silently
            # get the old data.
            different = config is not None and (
                config.to_dict() != saved.to_dict() or seed != saved_seed
            )
            if different:
                raise ValueError(
                    f"{root} already holds a simulation made with different "
                    "settings or a different seed. Use a new folder for each "
                    "simulation."
                )
            return saved

        if config is None:
            config = SimConfig()
        logger.info("Simulating a '%s' cohort into %s", config.scenario, root)
        data = simulate(config, seed=seed)

        n_labeled = config.n_labeled
        n_people = len(data.phenotype)
        # Unlabelled people have no measured phenotype, so we leave it empty.
        phenotype = pd.Series(data.phenotype).astype(float)
        phenotype.iloc[n_labeled:] = np.nan
        # Store each person's biomarkers as one text cell, e.g. "0.1;-1.2;0.5".
        biomarker_text = []
        for row in data.biomarkers:
            biomarker_text.append(";".join(f"{value:.6f}" for value in row))
        # The first n_labeled people are labeled, the rest are unlabeled.
        cohort = ["labeled"] * n_labeled + ["unlabeled"] * (n_people - n_labeled)
        # Give each person an id like "ind_000042".
        individual_ids = []
        for i in range(n_people):
            individual_ids.append(f"ind_{i:06d}")
        table = pd.DataFrame(
            {
                "individual_id": individual_ids,
                "cohort": cohort,
                "biomarkers": biomarker_text,
                "phenotype": phenotype,
            }
        )
        # Give each variant a name like "var_0007".
        variant_names = []
        for j in range(config.n_variants):
            variant_names.append(f"var_{j:04d}")
        truth = pd.DataFrame(
            {
                "variant": variant_names,
                "causal_target": data.causal_target,
                "causal_biomarker": data.causal_biomarker,
                "mediated": data.mediated,
                "bypass": data.bypass,
            }
        )

        np.save(os.path.join(root, GENOTYPES_FILE), data.genotypes)
        truth.to_csv(os.path.join(root, TRUTH_FILE), index=False)
        with open(config_file, "w") as f:
            json.dump({"config": config.to_dict(), "seed": seed}, f, indent=2)
        # Written last: its existence means "all the other files are ready".
        table.to_csv(events_path, index=False)
        return config

    @staticmethod
    def _read_saved_config(config_file: str) -> SimConfig:
        """Reads the settings saved next to the data."""
        if not os.path.exists(config_file):
            raise ValueError(
                f"Found simulated data but no {CONFIG_FILE} next to it in "
                f"{os.path.dirname(config_file)}"
            )
        with open(config_file) as f:
            return SimConfig(**json.load(f)["config"])

    @staticmethod
    def _read_saved_seed(config_file: str) -> int:
        """Reads the seed saved next to the data (0 if none was saved)."""
        with open(config_file) as f:
            return int(json.load(f).get("seed", 0))

    # ------------------------------------------------------------------
    # Reading the arrays back (used for GWAS and scoring)
    # ------------------------------------------------------------------
    def load_cohort(self, cohort: str) -> dict[str, np.ndarray]:
        """Returns the arrays of one cohort, in a fixed order.

        Args:
            cohort: ``"labeled"`` or ``"unlabeled"``.

        Returns:
            Dict with ``individual_id`` (strings), ``genotypes`` (people by
            variants), ``biomarkers`` (people by biomarkers) and
            ``phenotype`` (all NaN for the unlabeled cohort).

        Raises:
            ValueError: If ``cohort`` is not one of the two names.
        """
        if cohort not in COHORTS:
            raise ValueError(f"cohort must be one of {COHORTS}, got '{cohort}'")
        # Read biomarkers as text: with one biomarker the cell has no ";" and
        # pandas would otherwise turn it into a float.
        table = pd.read_csv(
            os.path.join(self.root, EVENTS_FILE), dtype={"biomarkers": str}
        )
        genotypes = np.load(os.path.join(self.root, GENOTYPES_FILE))
        rows = (table["cohort"] == cohort).to_numpy()
        # Turn each "0.1;-1.2;0.5" text cell back into a row of numbers.
        biomarker_rows = []
        for text in table.loc[rows, "biomarkers"]:
            biomarker_rows.append([float(value) for value in text.split(";")])
        biomarkers = np.array(biomarker_rows).reshape(
            len(biomarker_rows), self.sim_config.n_biomarkers
        )
        return {
            "individual_id": table.loc[rows, "individual_id"].to_numpy(),
            "genotypes": genotypes[rows].astype(float),
            "biomarkers": biomarkers,
            "phenotype": table.loc[rows, "phenotype"].to_numpy(dtype=float),
        }

    def get_truth(self) -> pd.DataFrame:
        """Returns the ground truth: which variants are causal, per variant."""
        return pd.read_csv(os.path.join(self.root, TRUTH_FILE))

    @property
    def default_task(self):
        """The default task: train on the labelled people.

        Returns:
            PhenotypeImputation: Task producing the labelled-cohort samples.
        """
        from pyhealth.tasks import PhenotypeImputation

        return PhenotypeImputation()
