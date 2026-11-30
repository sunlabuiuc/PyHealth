# Authors:
#   Sushmit Mallik (smallik3@gatech.edu)
#   Joyeeta Sharma (jsharma66@gatech.edu)
#
# Paper: Deep Reinforcement Learning for Closed-Loop Blood Glucose Control
# Fox et al., MLHC 2020
# Paper URL: https://proceedings.mlr.press/v126/fox20a.html
# Source: https://github.com/MLD3/RL4BG

from pathlib import Path
from typing import Any

from pyhealth.datasets import BaseDataset


class SimGlucoseDataset(BaseDataset):
    """Dataset for simulated blood glucose control.

    Loads virtual patient physiological parameters and insulin
    controller parameters from the RL4BG simulator used by
    Fox et al. (2020).

    The dataset contains three tables:

        - simglucose: Virtual patient physiological parameters.
        - quest2: Basal-bolus controller parameters.
        - pid_params: PID controller parameters.

    The original dataset contains 30 virtual patients, consisting
    of 10 adults, 10 adolescents, and 10 children.

    Each patient is represented by static parameter records rather
    than pre-generated glucose trajectories. Simulation trajectories
    can be generated using GlucoseControlTask.

    Args:
        root (str): Directory containing the patient parameter CSV files.
            Defaults to "./bgp/simglucose/params".
        dataset_name (str): Name used to identify the dataset.
        config_path (str | Path | None): Path to the YAML configuration
            file. If None, the default SimGlucose configuration is used.
        **kwargs: Additional arguments passed to BaseDataset.

    Examples:
        >>> from pyhealth.datasets import SimGlucoseDataset
        >>> dataset = SimGlucoseDataset(
        ...     root="bgp/simglucose/params"
        ... )  # doctest: +SKIP
        >>> dataset.stats()  # doctest: +SKIP
        >>> patient = dataset.get_patient("adult#001")  # doctest: +SKIP

    Getting the data:
        From the PyHealth repository root, run::

            python examples/glucose_control/setup_rl4bg.py --target .

        The parameter files are placed in ``bgp/simglucose/params``,
        which is the default dataset root when running from the
        repository root.
    """

    def __init__(
        self,
        root: str = "./bgp/simglucose/params",
        dataset_name: str = "simglucose",
        config_path: str | Path | None = None,
        **kwargs: Any,
    ) -> None:
        if config_path is None:
            config_path = Path(__file__).parent / "configs" / "simglucose.yaml"

        super().__init__(
            root=root,
            tables=["simglucose", "quest2", "pid_params"],
            dataset_name=dataset_name,
            config_path=config_path,
            **kwargs,
        )
