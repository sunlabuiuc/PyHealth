"""MedNLI dataset for our reproduction of Li et al. (2025).

Contributors: Qinxi Yu, Henry Che
Paper: "Are Clinical T5 Models Better for Clinical Text?" (ML4H 2025)
    https://proceedings.mlr.press/v259/li25a.html
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..tasks import MedNLIClassification
from .base_dataset import BaseDataset
from .splitter import Split

SPLITS = ("train", "dev", "test")


@dataclass(frozen=True)
class MedNLIOfficialSplit(Split):
    """Keeps the official MedNLI train/dev/test parts in ``set_task``.

    Record IDs look like ``"train:<pairID>"``, so we read the part off the ID.

    Examples:
        >>> MedNLIOfficialSplit().split_indices(
        ...     {"train:a": [0], "dev:b": [1], "test:c": [2]}
        ... )
        [array([0]), array([1]), array([2])]
    """

    def to_dict(self) -> dict:
        return {"kind": "mednli_official"}

    def split_indices(self, patient_to_index: dict) -> list[np.ndarray]:
        parts = {s: [] for s in SPLITS}
        for key, indices in patient_to_index.items():
            parts[key.split(":", 1)[0]].extend(indices)
        return [np.array(sorted(parts[s]), dtype=np.int64) for s in SPLITS]


class MedNLIDataset(BaseDataset):
    """MedNLI v1.0.0, sentence pairs from clinical notes labeled entailment,
    contradiction or neutral. You need credentialed PhysioNet access to
    download it: https://physionet.org/content/mednli/1.0.0/

    ``root`` is the folder with ``mli_{train,dev,test}_v1.jsonl``. Each pair
    becomes one record, with ID ``"{split}:{pairID}"``.

    Examples:
        >>> dataset = MedNLIDataset(root="/path/to/mednli/1.0.0")
        >>> train, dev, test = dataset.set_task(split=MedNLIOfficialSplit())
    """

    def __init__(self, root: str, cache_dir: str | None = None, **kwargs) -> None:
        self.prepare_metadata(root)
        super().__init__(
            root=root,
            tables=["mednli"],
            dataset_name="mednli",
            config_path=str(Path(__file__).parent / "configs" / "mednli.yaml"),
            cache_dir=cache_dir,
            **kwargs,
        )

    @staticmethod
    def prepare_metadata(root: str) -> None:
        """Puts the three JSONL files into one CSV for BaseDataset to load.

        Examples:
            >>> MedNLIDataset.prepare_metadata("/path/to/mednli/1.0.0")
        """
        out = Path(root) / "mednli-metadata-pyhealth.csv"
        if out.exists():
            return
        frames = []
        for split in SPLITS:
            path = Path(root) / f"mli_{split}_v1.jsonl"
            if not path.exists():
                raise FileNotFoundError(f"{path} not found; download MedNLI v1.0.0")
            df = pd.read_json(path, lines=True, dtype=False)
            frames.append(
                pd.DataFrame(
                    {
                        "pair_key": split + ":" + df["pairID"].astype(str),
                        "pair_id": df["pairID"].astype(str),
                        "split": split,
                        "premise": df["sentence1"],
                        "hypothesis": df["sentence2"],
                        "gold_label": df["gold_label"],
                    }
                )
            )
        pd.concat(frames).to_csv(out, index=False)

    @property
    def default_task(self) -> MedNLIClassification:
        return MedNLIClassification()
