# Author: Aditya Kumar
# Description: Published bedside scores of critical care, as rule-based
#     ModelBenchmark models (BTY-110, research question RQ6).
# Paper: The Third International Consensus Definitions for Sepsis and Septic
#     Shock (Sepsis-3) (Singer et al., JAMA 2016;315(8):801-810)
# Link: https://doi.org/10.1001/jama.2016.0287
"""Bedside scores of critical care, built on :class:`ClinicalScore`.

Each is a published rule a clinician can apply without a computer. Running one
as a model puts it on the same splits, seeds and metrics as the learned models
it is compared with.
"""

from collections.abc import Mapping
from typing import ClassVar

from .clinical_scores import ClinicalScore, ScoreItem

__all__ = ["QSOFAScore"]


class QSOFAScore(ClinicalScore):
    """The quick SOFA score (qSOFA), 0 to 3 points.

    Singer M, Deutschman CS, Seymour CW, et al. The Third International
    Consensus Definitions for Sepsis and Septic Shock (Sepsis-3). JAMA
    2016;315(8):801-810 (https://doi.org/10.1001/jama.2016.0287), which gives
    the three criteria and the cutoff of 2 or more.

    ================================  ======  =====================
    Item (input field)                Points  Present when
    ================================  ======  =====================
    ``respiratory_rate``              1       >= 22 breaths/min
    ``altered_mentation``             1       Glasgow Coma Scale < 15
    ``systolic_bp``                   1       <= 100 mmHg
    ================================  ======  =====================

    Mentation is read from the three Glasgow Coma Scale components, since that
    is how intensive-care tables record it. A patient missing any component
    scores no point for mentation, as for any missing value.

    qSOFA was published to flag patients at risk of a poor outcome outside the
    intensive care unit, not to diagnose sepsis, and the consensus paper is
    explicit that it is not part of the definition of sepsis. Read a comparison
    against a learned model with that in mind.

    Examples:
        >>> from pyhealth.benchmarks import QSOFAScore
        >>> QSOFAScore.max_score()
        3
        >>> QSOFAScore.threshold("high_risk")
        0.5
    """

    items: ClassVar[tuple[ScoreItem, ...]] = (
        ScoreItem("respiratory_rate", 1, at_least=22.0, unit="breaths/min"),
        ScoreItem(
            "altered_mentation",
            1,
            below=15.0,
            sum_of=("gcs_eye", "gcs_verbal", "gcs_motor"),
        ),
        ScoreItem("systolic_bp", 1, at_most=100.0, unit="mmHg"),
    )
    cutoffs: ClassVar[Mapping[str, int]] = {"high_risk": 2}
