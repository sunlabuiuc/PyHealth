"""Simulated patient risk-progression trajectories with known latent states.

Contributors:
    Xuejun Zhang (NetID: xuejunz2)
    Shujin Wu (NetID: shujinwu)

Paper being reproduced:
    Noroozizadeh, Weiss and Chen (2023), "Temporal Supervised Contrastive
    Learning for Modeling Patient Risk Progression". ML4H 2023, PMLR 225.
    Link: https://proceedings.mlr.press/v225/noroozizadeh23a.html

Description:
    :class:`RiskProgressionSimDataset` is the synthetic benchmark of Section
    4.1 and Appendix A.4.3 of the paper, written as a normal PyHealth
    dataset. Every simulated patient has three visits and one outcome. The
    visits lie on a circle and move through ten known latent states, so a
    learned embedding can be scored against the truth. Nothing needs to be
    downloaded: pointing the dataset at an empty folder makes it simulate the
    cohort and write the two tables it needs there.

    Two optional settings go beyond the paper and are used by the ablation
    study in the example script
    ``examples/risk_progression_sim_risk_progression_prediction_temporalscl.py``:
    extra noise-only features and missing values.
"""

import json
import logging
import math
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .base_dataset import BaseDataset

if TYPE_CHECKING:
    from pyhealth.tasks import RiskProgressionPrediction

logger = logging.getLogger(__name__)

# Names of the files written into ``root``.
VISITS_FILE = "risk-progression-sim-visits.csv"  # one row per visit
PATIENTS_FILE = "risk-progression-sim-patients.csv"  # one row per patient
CONFIG_FILE = "sim_config.json"  # the settings that produced the data

# The four possible trajectories of Figure 4.1(a): rows are trajectories,
# columns are the three visits, values are angles on the unit circle.
TRAJECTORY_ANGLES_DEG: tuple[tuple[float, float, float], ...] = (
    (0.0, 45.0, 80.0),
    (180.0, 135.0, 100.0),
    (0.0, -45.0, -80.0),
    (180.0, -135.0, -100.0),
)
# Outcome of each trajectory. As in the authors' code, the two trajectories in
# the upper half of the circle are the positive class.
TRAJECTORY_OUTCOMES: tuple[int, ...] = (1, 1, 0, 0)
# Latent state of each visit. The two classes share their first states (0 and
# 180 degrees), so there are ten states, not twelve.
TRAJECTORY_STATES: tuple[tuple[int, int, int], ...] = (
    (0, 2, 4),
    (1, 3, 5),
    (0, 6, 8),
    (1, 7, 9),
)
# Angle of each of the ten latent states, indexed by state id.
STATE_ANGLES_DEG: tuple[float, ...] = (
    0.0,
    180.0,
    45.0,
    135.0,
    80.0,
    100.0,
    -45.0,
    -135.0,
    -80.0,
    -100.0,
)
NUM_STATES = len(STATE_ANGLES_DEG)
NUM_VISITS = 3
NUM_SIGNAL_FEATURES = 2

# Appendix A.4.3 gives the noise on the angles as "N(0, 8)" and does not say
# whether the 8 is a variance or a standard deviation. As a variance, the
# usual notation, it is a standard deviation of sqrt(8) = 2.83 degrees. The
# authors' generator and released data file use sigma = 0.05 radians (2.86
# degrees), which agrees with that reading, so this is the default.
# (The released file also places the later states at 40/140 and 75/105
# degrees instead of the 45/135 and 80/100 degrees stated in the paper.)
AUTHORS_CODE_NOISE_STD_DEG = math.degrees(0.05)
# The same "N(0, 8)" read as a standard deviation of 8 degrees. A harder
# variant: the final states at 80 and 100 degrees overlap.
HIGH_NOISE_STD_DEG = 8.0

# Visits are one day apart, starting from an arbitrary fixed date.
TIME_ORIGIN = datetime(2000, 1, 1)
VISIT_GAP_HOURS = 24.0
TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"


@dataclass(frozen=True)
class RiskProgressionSimConfig:
    """Settings of the simulated cohort.

    The defaults give the cohort of the paper and the authors' code: 800
    patients (200 per trajectory), two features, and angle noise of 0.05
    radians.

    Args:
        n_per_pattern: Number of patients simulated for each of the four
            trajectories. The paper uses 200.
        noise_std_deg: Standard deviation, in degrees, of the Gaussian noise
            added to every visit's angle. The default is the 0.05 radians of
            the authors' code (:data:`AUTHORS_CODE_NOISE_STD_DEG`, about 2.9
            degrees). The paper writes the noise as N(0, 8): as a variance
            that is 2.83 degrees, as a standard deviation it is 8 degrees
            (:data:`HIGH_NOISE_STD_DEG`).
        n_nuisance: Number of extra features that carry no information
            (independent Gaussian noise). Our extension; the paper uses 0.
        nuisance_std: Standard deviation of the extra features.
        missing_rate: Probability that a feature value of a visit is missing
            (completely at random). Our extension; the paper uses 0.

    Raises:
        ValueError: If a setting is outside its valid range.

    Examples:
        >>> config = RiskProgressionSimConfig(n_per_pattern=5, n_nuisance=2)
        >>> config.n_features
        4
        >>> config.n_patients
        20
    """

    n_per_pattern: int = 200
    noise_std_deg: float = AUTHORS_CODE_NOISE_STD_DEG
    n_nuisance: int = 0
    nuisance_std: float = 1.0
    missing_rate: float = 0.0

    def __post_init__(self) -> None:
        if self.n_per_pattern < 1:
            raise ValueError("n_per_pattern must be at least 1")
        if self.noise_std_deg < 0:
            raise ValueError("noise_std_deg must not be negative")
        if self.n_nuisance < 0:
            raise ValueError("n_nuisance must not be negative")
        if self.nuisance_std < 0:
            raise ValueError("nuisance_std must not be negative")
        if not 0.0 <= self.missing_rate < 1.0:
            raise ValueError("missing_rate must be in [0, 1)")

    @property
    def n_features(self) -> int:
        """Number of features per visit (2 signal features plus nuisance)."""
        return NUM_SIGNAL_FEATURES + self.n_nuisance

    @property
    def n_patients(self) -> int:
        """Total number of simulated patients."""
        return len(TRAJECTORY_ANGLES_DEG) * self.n_per_pattern

    def to_dict(self) -> dict[str, Any]:
        """Returns the settings as a plain dictionary."""
        return asdict(self)


def simulate_risk_progression(
    config: RiskProgressionSimConfig | None = None, seed: int = 0
) -> dict[str, np.ndarray]:
    """Simulates the cohort and returns it as arrays.

    Each visit's angle is its state's angle plus Gaussian noise; the two
    signal features are the cosine and sine of that angle. The angle noise,
    the nuisance features and the missing-value mask use separate random
    streams, so changing one setting leaves the other draws unchanged. For
    example, two cohorts that differ only in ``n_nuisance`` share their signal
    features exactly.

    Args:
        config: Simulation settings. Defaults to the paper's settings.
        seed: Random seed.

    Returns:
        Dictionary with ``features`` (patients x 3 visits x features, NaN
        where a value is missing), ``state`` (patients x 3, values 0 to 9),
        ``outcome`` (patients, values 0 or 1) and ``pattern`` (patients,
        values 0 to 3: the row of :data:`TRAJECTORY_ANGLES_DEG`).

    Examples:
        >>> data = simulate_risk_progression(
        ...     RiskProgressionSimConfig(n_per_pattern=2), seed=0
        ... )
        >>> data["features"].shape
        (8, 3, 2)
        >>> data["outcome"].tolist()
        [1, 1, 1, 1, 0, 0, 0, 0]
    """
    if config is None:
        config = RiskProgressionSimConfig()
    pattern = np.repeat(np.arange(len(TRAJECTORY_ANGLES_DEG)), config.n_per_pattern)
    n_patients = pattern.size

    angle_rng = np.random.default_rng([seed, 0])
    nuisance_rng = np.random.default_rng([seed, 1])
    missing_rng = np.random.default_rng([seed, 2])

    centers = np.asarray(TRAJECTORY_ANGLES_DEG, dtype=np.float64)[pattern]
    noise = angle_rng.standard_normal((n_patients, NUM_VISITS))
    angles = np.deg2rad(centers + config.noise_std_deg * noise)
    features = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    if config.n_nuisance > 0:
        nuisance = config.nuisance_std * nuisance_rng.standard_normal(
            (n_patients, NUM_VISITS, config.n_nuisance)
        )
        features = np.concatenate((features, nuisance), axis=-1)
    if config.missing_rate > 0:
        missing = missing_rng.random(features.shape) < config.missing_rate
        features = np.where(missing, np.nan, features)

    return {
        "features": features,
        "state": np.asarray(TRAJECTORY_STATES, dtype=np.int64)[pattern],
        "outcome": np.asarray(TRAJECTORY_OUTCOMES, dtype=np.int64)[pattern],
        "pattern": pattern.astype(np.int64),
    }


class RiskProgressionSimDataset(BaseDataset):
    """Simulated risk-progression trajectories with ten known latent states.

    This is the synthetic dataset of Noroozizadeh et al. (2023). Each patient
    has three visits, one day apart, and a binary outcome that is only known
    for the whole trajectory (the paper's "static outcome" case). A visit has
    two features: the coordinates of a noisy point on the unit circle. There
    are four possible trajectories (see :data:`TRAJECTORY_ANGLES_DEG`). The
    two outcome classes start from the same two states, so the first visit
    says nothing about the outcome, and two patients with the same outcome can
    be in clearly different states.

    Because the latent state of every visit is known, the dataset can check
    whether a model's embedding separates the ten states, which real clinical
    data cannot do.

    Files written to ``root`` the first time (small, plain files):

    * ``risk-progression-sim-visits.csv``: one row per visit, with columns
      ``patient_id``, ``visit_time``, ``step`` (0, 1 or 2), ``features``
      (numbers separated by ``;``, ``nan`` where missing) and ``state`` (the
      true latent state, 0 to 9).
    * ``risk-progression-sim-patients.csv``: one row per patient, with columns
      ``patient_id``, ``pattern`` (which of the four trajectories) and
      ``outcome`` (0 or 1).
    * ``sim_config.json``: the settings and seed used.

    Args:
        root: Folder to read from, or to write the simulated data into. Use a
            new, empty folder for each different simulation.
        config: Simulation settings. Leave as None to reuse the settings
            already saved in ``root``, or to use the paper's settings if
            ``root`` is empty.
        seed: Random seed used when simulating. Ignored when ``config`` is
            None and ``root`` already holds a simulation.
        dataset_name: Optional name. Defaults to ``"risk_progression_sim"``.
        config_path: Optional path to a table-config yaml. Defaults to the
            one shipped in ``pyhealth/datasets/configs``.
        **kwargs: Passed on to :class:`BaseDataset` (``cache_dir``,
            ``num_workers``, ``dev``).

    Raises:
        ValueError: If ``config`` is given and ``root`` already holds a
            simulation made with different settings or a different seed, or
            if ``root`` holds only part of a simulation.

    Examples:
        >>> import tempfile
        >>> from pyhealth.datasets import RiskProgressionSimDataset
        >>> from pyhealth.datasets.risk_progression_sim import (
        ...     RiskProgressionSimConfig,
        ... )
        >>> dataset = RiskProgressionSimDataset(
        ...     root=tempfile.mkdtemp(),
        ...     config=RiskProgressionSimConfig(n_per_pattern=5),
        ...     seed=0,
        ... )
        >>> dataset.sim_config.n_patients
        20
        >>> samples = dataset.set_task()  # doctest: +SKIP
        >>> samples[0]["trajectory"].shape  # doctest: +SKIP
        torch.Size([3, 2])
    """

    def __init__(
        self,
        root: str,
        config: RiskProgressionSimConfig | None = None,
        seed: int = 0,
        dataset_name: str | None = None,
        config_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        if config_path is None:
            config_path = str(
                Path(__file__).parent / "configs" / "risk_progression_sim.yaml"
            )
        self.sim_config, self.sim_seed = self.prepare_data(root, config, seed)
        super().__init__(
            root=root,
            tables=["visits", "patients"],
            dataset_name=dataset_name or "risk_progression_sim",
            config_path=config_path,
            **kwargs,
        )

    @staticmethod
    def prepare_data(
        root: str,
        config: RiskProgressionSimConfig | None = None,
        seed: int = 0,
    ) -> tuple[RiskProgressionSimConfig, int]:
        """Simulates a cohort into ``root`` unless one is already there.

        Args:
            root: Folder to write into (created if missing).
            config: Settings to simulate with, or None (see class docs).
            seed: Random seed. Ignored when ``config`` is None and ``root``
                already holds a simulation.

        Returns:
            The settings and the seed that the data in ``root`` was simulated
            with.

        Raises:
            ValueError: If ``config`` is given and ``root`` holds a simulation
                with other settings or another seed, or if ``root`` holds
                data files without the saved settings.
        """
        os.makedirs(root, exist_ok=True)
        visits_path = os.path.join(root, VISITS_FILE)
        patients_path = os.path.join(root, PATIENTS_FILE)
        config_file = os.path.join(root, CONFIG_FILE)

        if os.path.exists(visits_path):
            if not (os.path.exists(config_file) and os.path.exists(patients_path)):
                raise ValueError(
                    f"{root} holds {VISITS_FILE} but not {PATIENTS_FILE} and "
                    f"{CONFIG_FILE}. Use a new, empty folder."
                )
            with open(config_file) as f:
                saved = json.load(f)
            saved_config = RiskProgressionSimConfig(**saved["config"])
            saved_seed = int(saved["seed"])
            # Reusing the folder is only safe if it holds the same simulation.
            if config is not None and (config != saved_config or seed != saved_seed):
                raise ValueError(
                    f"{root} already holds a simulation made with different "
                    "settings or a different seed. Use a new folder for each "
                    "simulation."
                )
            return saved_config, saved_seed

        if config is None:
            config = RiskProgressionSimConfig()
        logger.info("Simulating %d patients into %s", config.n_patients, root)
        data = simulate_risk_progression(config, seed=seed)

        patient_ids = [f"sim_{i:06d}" for i in range(config.n_patients)]
        visit_rows = []
        for i, patient_id in enumerate(patient_ids):
            for step in range(NUM_VISITS):
                visit_time = TIME_ORIGIN + timedelta(hours=VISIT_GAP_HOURS * step)
                values = data["features"][i, step]
                visit_rows.append(
                    {
                        "patient_id": patient_id,
                        "visit_time": visit_time.strftime(TIMESTAMP_FORMAT),
                        "step": step,
                        "features": ";".join(f"{value:.6f}" for value in values),
                        "state": int(data["state"][i, step]),
                    }
                )
        patients = pd.DataFrame(
            {
                "patient_id": patient_ids,
                "pattern": data["pattern"],
                "outcome": data["outcome"],
            }
        )

        patients.to_csv(patients_path, index=False)
        with open(config_file, "w") as f:
            json.dump({"config": config.to_dict(), "seed": seed}, f, indent=2)
        # Written last: its existence means "all the other files are ready".
        pd.DataFrame(visit_rows).to_csv(visits_path, index=False)
        return config, seed

    def feature_medians(self, patient_ids: Sequence[str] | None = None) -> list[float]:
        """Median of every feature over the recorded (non-missing) values.

        Use it as ``fill_values`` of
        :class:`~pyhealth.tasks.RiskProgressionPrediction`. Pass the training
        patients only, so that held-out patients do not shape the imputation.

        The medians are read from the visits file in ``root``, which holds the
        whole simulated cohort. With ``dev=True`` the dataset loads only some
        of these patients, so pass their ids to stay within that subset.

        Args:
            patient_ids: Patients to compute the medians on. None uses all.

        Returns:
            One median per feature; 0.0 for a feature that is never recorded.

        Examples:
            >>> import tempfile
            >>> from pyhealth.datasets.risk_progression_sim import (
            ...     RiskProgressionSimConfig,
            ...     RiskProgressionSimDataset,
            ... )
            >>> dataset = RiskProgressionSimDataset(
            ...     root=tempfile.mkdtemp(),
            ...     config=RiskProgressionSimConfig(n_per_pattern=5),
            ... )
            >>> len(dataset.feature_medians())
            2
        """
        visits = pd.read_csv(
            os.path.join(self.root, VISITS_FILE), dtype={"features": str}
        )
        if patient_ids is not None:
            visits = visits[visits["patient_id"].isin(set(patient_ids))]
        values = np.array(
            [[float(v) for v in text.split(";")] for text in visits["features"]]
        ).reshape(len(visits), self.sim_config.n_features)
        medians = []
        for column in values.T:
            recorded = column[~np.isnan(column)]
            medians.append(float(np.median(recorded)) if recorded.size else 0.0)
        return medians

    @property
    def default_task(self) -> "RiskProgressionPrediction":
        """The default task: predict the outcome from the whole trajectory.

        Returns:
            RiskProgressionPrediction: Task with its default settings.
        """
        from pyhealth.tasks import RiskProgressionPrediction

        return RiskProgressionPrediction()
