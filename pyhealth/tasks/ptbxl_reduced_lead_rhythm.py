"""Reduced-lead PTB-XL rhythm classification.

Author: Lawson Darrow (NetID: ldarrow2).
Related paper: Sethi et al., "ProtoECGNet: Case-Based Interpretable Deep
Learning for Multi-Label ECG Classification with Contrastive Learning" (2025).
https://proceedings.mlr.press/v298/sethi25a.html
Dataset: PTB-XL, https://physionet.org/content/ptb-xl/1.0.3/
"""

import numpy as np

from .ptbxl_label_group_classification import PTBXLLabelGroupClassification
from .signal_forecasting import PTBXL_LEADS


class PTBXLReducedLeadRhythm(PTBXLLabelGroupClassification):
    """Predict the ProtoECGNet rhythm labels with a fixed set of observed leads.

    Omitted leads are zeroed after preprocessing, preserving the 12-channel
    layout expected by a model trained on complete ECGs. The rhythm cohort,
    multi-label targets and official folds are identical across lead sets.
    Inputs must follow the standard PTB-XL WFDB channel order.

    Args:
        scp_statements_path: Path to the dataset's SCP statement table.
        lead_set: All 12 leads ("all"), the six limb leads ("limb"), or
            lead II alone ("II").

    Examples:
        >>> from pyhealth.tasks import PTBXLReducedLeadRhythm
        >>> task = PTBXLReducedLeadRhythm("scp_statements.csv", lead_set="II")
        >>> task.mask_signal(np.ones((12, 1000))).sum()
        np.float64(1000.0)
    """

    task_name = "PTBXLReducedLeadRhythm"

    def __init__(self, scp_statements_path: str, lead_set: str = "all") -> None:
        super().__init__(scp_statements_path, group="rhythm")
        if lead_set not in ("all", "limb", "II"):
            raise ValueError("lead_set must be 'all', 'limb', or 'II'")
        self.lead_set = lead_set

    def mask_signal(self, signal: np.ndarray) -> np.ndarray:
        """Return masked ECGs for paired evaluation on the same recordings.

        Args:
            signal: Preprocessed array of shape (12, time) or (batch, 12, time).

        Returns:
            A copy of the same shape and dtype, with unobserved channels zeroed.
        """
        if signal.ndim not in (2, 3) or signal.shape[-2] != len(PTBXL_LEADS):
            raise ValueError("expected (12, time) or (batch, 12, time) in PTB-XL order")
        result = signal.copy()
        if self.lead_set == "limb":
            result[..., PTBXL_LEADS.index("V1") :, :] = 0
        elif self.lead_set == "II":
            result[..., : PTBXL_LEADS.index("II"), :] = 0
            result[..., PTBXL_LEADS.index("II") + 1 :, :] = 0
        return result

    def _prepare_signal(self, signal_file: str, sampling_rate: int) -> np.ndarray:
        """Apply the selected lead mask after high-pass filtering and z-scoring."""
        signal = super()._prepare_signal(signal_file, sampling_rate)
        return self.mask_signal(signal)
