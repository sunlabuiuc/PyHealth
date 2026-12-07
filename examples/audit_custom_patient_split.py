"""Check a custom PyHealth split before training. Run with Python 3.12+.

The demo uses invented patient IDs and visit indices with no dependencies.
For a PyHealth task, pass the same patient-to-index mapping your custom Split
used and its returned arrays of indices, in train/validation/test order.
"""

from itertools import combinations


def audit_patient_split(patient_to_index, parts):
    """Return patient overlaps, missing patients, and omitted visits."""
    patient_for_index = {
        index: patient
        for patient, visits in patient_to_index.items()
        for index in visits
    }
    visits_by_part = {name: set(indices) for name, indices in parts.items()}
    patients_by_part = {
        name: {patient_for_index[index] for index in indices}
        for name, indices in visits_by_part.items()
    }

    overlaps = {}
    for (left, left_ids), (right, right_ids) in combinations(
        patients_by_part.items(), 2
    ):
        shared = left_ids & right_ids
        if shared:
            overlaps[left, right] = sorted(shared)

    assigned_patients = set().union(*patients_by_part.values())
    assigned_visits = set().union(*visits_by_part.values())
    return {
        "patients_shared_between_parts": overlaps,
        "patients_without_any_assigned_visits": sorted(
            patient_to_index.keys() - assigned_patients
        ),
        "omitted_visit_indices": sorted(patient_for_index.keys() - assigned_visits),
    }


if __name__ == "__main__":
    patient_visits = {"p01": [0, 1], "p02": [2, 3], "p03": [4], "p04": [5, 6]}
    clean = {"train": [0, 1, 2, 3], "validation": [4], "test": [5, 6]}
    # Different visits from p01 land in separate parts, and p03 is omitted.
    overlap = {"train": [0, 2, 3], "validation": [1], "test": [5, 6]}
    for label, parts in (("Complete holdout", clean), ("Overlap and omission", overlap)):
        print(label)
        for check, result in audit_patient_split(patient_visits, parts).items():
            print(f"  {check}: {result}")
