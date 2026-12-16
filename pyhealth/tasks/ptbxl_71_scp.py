import ast
import json
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd

from pyhealth.data import Patient
from pyhealth.tasks.base_task import BaseTask


def parse_scp_codes(raw_codes: Any) -> dict[str, float]:
    """Parse SCP code dictionaries from in-memory dicts or serialized strings.

    >>> from pyhealth.tasks.ptbxl_71_scp import parse_scp_codes
    >>> parse_scp_codes("{'NORM': 100.0, 'IMI': 80.0}")
    {'NORM': 100.0, 'IMI': 80.0}
    """
    if isinstance(raw_codes, dict):
        return {str(k).strip(): float(v) for k, v in raw_codes.items()}
    if isinstance(raw_codes, str) and raw_codes.strip():
        try:
            parsed = json.loads(raw_codes)
        except json.JSONDecodeError:
            # Safely parse Python dict literals without eval()
            parsed = ast.literal_eval(raw_codes)
        if isinstance(parsed, dict):
            return {str(k).strip(): float(v) for k, v in parsed.items()}
    return {}


class PTBXLDiagnosticSCPClassification(BaseTask):
    """Multi-label classification on PTB-XL using SCP codes with diagnostic == 1.

    Filters `scp_statements.csv` to rows where `diagnostic == 1` rather than
    grouping solely into high-level diagnostic superclasses.

    >>> import tempfile
    >>> from pathlib import Path
    >>> from types import SimpleNamespace
    >>> import pandas as pd
    >>> from pyhealth.tasks.ptbxl_71_scp import PTBXLDiagnosticSCPClassification
    >>> with tempfile.TemporaryDirectory() as tmp_dir:
    ...     csv_path = Path(tmp_dir) / "scp_statements.csv"
    ...     pd.DataFrame({"diagnostic": [1, 0]}, index=["NORM", "ART"]).to_csv(csv_path)
    ...     task = PTBXLDiagnosticSCPClassification(scp_statements_path=str(csv_path))
    ...     patient = SimpleNamespace(
    ...         patient_id="p1",
    ...         get_events=lambda event_type="records": [
    ...             SimpleNamespace(record_id=1, signal=[0.0], scp_codes={"NORM": 100.0})
    ...         ],
    ...     )
    ...     samples = task(patient)
    ...     samples[0]["labels"]
    ['NORM']
    """

    task_name: str = "PTBXLDiagnosticSCPClassification"
    input_schema: ClassVar[dict[str, str]] = {"signal": "tensor"}
    output_schema: ClassVar[dict[str, str]] = {"labels": "multilabel"}

    def __init__(
        self,
        scp_statements_path: str,
        min_likelihood: float | None = None,
    ):
        self.scp_statements_path = Path(scp_statements_path)
        self.min_likelihood = min_likelihood

        # Load SCP statement metadata and keep entries flagged as diagnostic
        df = pd.read_csv(self.scp_statements_path, index_col=0)
        df.index = df.index.astype(str).str.strip()
        diag_mask = df["diagnostic"].fillna(0).astype(int) == 1
        self.valid_codes: set[str] = set(df.index[diag_mask])

        super().__init__()

    def _extract_labels(self, raw_codes: Any) -> list[str]:
        codes = parse_scp_codes(raw_codes)
        matched: list[str] = []
        for code, likelihood in codes.items():
            if code not in self.valid_codes:
                continue
            if self.min_likelihood is not None and likelihood < self.min_likelihood:
                continue
            matched.append(code)
        # Sort deterministically so multi-label order is consistent across runs
        return sorted(set(matched))

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        samples: list[dict[str, Any]] = []
        events = patient.get_events(event_type="records")

        for event in events:
            raw_codes = getattr(event, "scp_codes", None)
            labels = self._extract_labels(raw_codes)

            # Skip records that contain no qualifying diagnostic SCP labels
            if not labels:
                continue

            signal = getattr(event, "signal", None)
            if signal is None:
                # Fall back to loading waveform from signal_file when available
                signal_file = getattr(event, "signal_file", None)
                if signal_file is not None:
                    from pyhealth.datasets.ptbxl import load_ptbxl_record

                    signal = load_ptbxl_record(signal_file)

            if signal is None:
                continue

            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "record_id": str(getattr(event, "record_id", "")),
                    "signal": signal,
                    "labels": labels,
                }
            )

        return samples