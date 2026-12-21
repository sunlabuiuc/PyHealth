"""One task class per EHRSHOT benchmark label, so every task has its own identity in a suite."""


from .benchmark_ehrshot import BenchmarkEHRShot

__all__ = [
    "EHRShotGuoICU",
    "EHRShotGuoLOS",
    "EHRShotGuoReadmission",
    "EHRShotLabAnemia",
    "EHRShotNewHyperlipidemia",
    "EHRShotNewHypertension",
]


class _EHRShotTask(BenchmarkEHRShot):
    """A :class:`~pyhealth.tasks.BenchmarkEHRShot` with its label fixed."""

    label_name: str = ""

    def __init__(self, omop_tables: list[str] | None = None) -> None:
        super().__init__(task=self.label_name, omop_tables=omop_tables)


class EHRShotGuoLOS(_EHRShotTask):
    """EHRSHOT ``guo_los``: length of stay of at least 7 days (binary).

    Examples:
        >>> EHRShotGuoLOS().task
        'guo_los'
    """

    label_name = "guo_los"


class EHRShotGuoReadmission(_EHRShotTask):
    """EHRSHOT ``guo_readmission``: readmission within 30 days (binary).

    Examples:
        >>> EHRShotGuoReadmission().task
        'guo_readmission'
    """

    label_name = "guo_readmission"


class EHRShotGuoICU(_EHRShotTask):
    """EHRSHOT ``guo_icu``: ICU transfer (binary).

    Examples:
        >>> EHRShotGuoICU().task
        'guo_icu'
    """

    label_name = "guo_icu"


class EHRShotNewHypertension(_EHRShotTask):
    """EHRSHOT ``new_hypertension``: first diagnosis of hypertension (binary).

    Examples:
        >>> EHRShotNewHypertension().task
        'new_hypertension'
    """

    label_name = "new_hypertension"


class EHRShotNewHyperlipidemia(_EHRShotTask):
    """EHRSHOT ``new_hyperlipidemia``: first diagnosis of hyperlipidemia (binary).

    Examples:
        >>> EHRShotNewHyperlipidemia().task
        'new_hyperlipidemia'
    """

    label_name = "new_hyperlipidemia"


class EHRShotLabAnemia(_EHRShotTask):
    """EHRSHOT ``lab_anemia``: anemia severity from the next lab result (multiclass).

    Examples:
        >>> EHRShotLabAnemia().task
        'lab_anemia'
    """

    label_name = "lab_anemia"
