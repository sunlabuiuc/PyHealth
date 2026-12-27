"""RQ7: first recorded acute asthma encounter after a stable asthma discharge."""

from datetime import timedelta

from .base_task import BaseTask


def _asthma(event):
    """Return (asthma, acute) for ICD-9-CM or ICD-10-CM diagnosis rows."""
    code = str(event.icd_code).strip().upper().replace(".", "")
    version = str(event.icd_version)
    if version == "9" and code.startswith("493"):
        return True, len(code) == 5 and code[-1] in "12"
    if version == "10" and code.startswith("J45"):
        acute = code[3:] in {
            "21", "22", "31", "32", "41", "42", "51", "52", "901", "902"
        }
        return True, acute
    return False, False


def _timeline(patient):
    """Pair each diagnosis with the start of its own hospital or ED encounter."""
    for stays, diagnoses, key in (
        ("admissions", "diagnoses_icd", "hadm_id"),
        ("edstays", "diagnosis", "stay_id"),
    ):
        starts = {
            str(getattr(e, key)): e.timestamp
            for e in patient.get_events(event_type=stays)
            if getattr(e, key) is not None
        }
        for row in patient.get_events(event_type=diagnoses):
            start = starts.get(str(getattr(row, key)))
            if start is None or row.timestamp is None or start > row.timestamp:
                continue
            asthma, acute = _asthma(row)
            if asthma:
                yield start, row.timestamp, acute, stays == "edstays"


class AsthmaExacerbationMIMIC4(BaseTask):
    """One sample per patient. See leaderboard/research/rq7/asthma.md.

    Dynamic channels are weekly counts of stable asthma diagnoses recorded
    at discharge, ED asthma diagnoses, controller orders and reliever orders.
    The outcome is a subsequent recorded encounter, not clinical onset.
    """

    task_name = "asthma_exacerbation_90d"
    views = {
        "dense": {"dynamic": ("dense_series", {"normalize": True})},
        "tabular": {"dynamic": ("tabular_series", {"normalize": True})},
        "events": {
            "dynamic": (
                "event_stream",
                {"names": ["stable", "ed", "controller", "reliever"],
                 "codes": {}, "units": {}},
            )
        },
    }
    default_view = "dense"
    input_schema = views[default_view]
    output_schema = {"label": "binary"}

    def __call__(self, patient):
        rows = list(_timeline(patient))
        index = min((end for _, end, acute, _ in rows if not acute), default=None)
        if index is None:
            return []
        onsets = [start for start, _, acute, _ in rows if acute]
        if any(start <= index for start in onsets):
            return []
        horizon = index + timedelta(days=90)
        label = int(any(index < start <= horizon for start in onsets))
        week = timedelta(days=7)
        values = [[0.0] * 4 for _ in range(26)]
        for _, end, acute, ed in rows:
            if not acute and index - 26 * week < end <= index:
                values[25 - (index - end) // week][int(ed)] += 1
        for order in patient.get_events(event_type="prescriptions"):
            t = order.timestamp
            if t is None or not index - 26 * week < t < index:
                continue
            drug = str(order.drug).lower()
            bucket = values[25 - (index - t) // week]
            if any(x in drug for x in ("budesonide", "fluticasone", "montelukast")):
                bucket[2] += 1
            if "albuterol" in drug or "salbutamol" in drug:
                bucket[3] += 1
        return [{
            "patient_id": patient.patient_id,
            "record_id": patient.patient_id,
            "dynamic": {"time": [168 * i for i in range(26)], "values": values},
            "label": label,
        }]
