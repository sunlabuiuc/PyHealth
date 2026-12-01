from pyhealth.tasks.adni_mri_classification import AdniMRIClassification
from pyhealth.data import Patient
import unittest
import polars as pl

def make_patient(patient_id, scans, event_type="scans"):
    patient_ids = []
    event_types = []
    session_ids = []
    diagnoses = []
    image_paths = []

    for i in range(len(scans)):
        session_id = scans[i][0]
        diagnosis = scans[i][1]

        patient_ids.append(patient_id)
        event_types.append(event_type)
        session_ids.append(session_id)
        diagnoses.append(diagnosis)
        image_paths.append(f"/mock/{session_id}.nii.gz")

    events_df = pl.DataFrame({
        "patient_id": patient_ids,
        "event_type": event_types,
        "timestamp": pl.Series([None] * len(scans), dtype=pl.Datetime),
        f"{event_type}/session_id": session_ids,
        f"{event_type}/diagnosis": pl.Series(diagnoses),
        f"{event_type}/image_path": image_paths,
    })

    patient = Patient(patient_id=patient_id, data_source=events_df)
    return patient

class TestAdniMRIClassificationTask(unittest.TestCase):
    def setUp(self):
        self.task = AdniMRIClassification()

    # Test running task on samples
    def test_sample_processing(self):
        patient = make_patient(
            "sub-ADNI001S0001",
            [('ses-M000', 'CN'),
            ('ses-M001', 'MCI'),
            ('ses-M002', 'AD')]
        )
        samples = self.task(patient)
        self.assertEqual(len(samples),3)
        self.assertEqual(
            sorted(s['visit_id'] for s in samples),
            ['ses-M000','ses-M001','ses-M002']
        )
        self.assertEqual({s['patient_id'] for s in samples}, {"sub-ADNI001S0001"})

    # Test label generation
    def test_label_mapping(self):
        label_map: ClassVar[dict[str, str]] = {"CN": "CN", "SMC": "CN",
                     "MCI": "MCI", "EMCI": "MCI", "LMCI": "MCI",
                     "AD": "AD", "DEMENTIA": "AD"}
        for key, value in label_map.items():
            with self.subTest(diagnosis=key):
                samples = self.task(
                    make_patient("sub-ADNI004S0004",[('ses-M003', key)])
                )
                self.assertEqual(samples[0]["label"], value)

    # Test feature format
    def test_sample_features(self):
        sample = self.task(make_patient("sub-ADNI005S0005", [('ses-M004', 'CN')]))[0]
        self.assertEqual(set(sample), {'patient_id', 'visit_id', 'nifti', 'label'})
        self.assertEqual(sample['nifti'], '/mock/ses-M004.nii.gz')
        self.assertEqual(set(self.task.input_schema), {'nifti'})
        self.assertEqual(set(self.task.output_schema), {'label'})

    # Test missing data, edge cases
    def test_missing_diagnosis(self):
        samples = self.task(
            make_patient("sub-ADNI006S0006", [("ses-M005", None),("ses-M006", "CN")])
        )
        self.assertEqual([s['visit_id'] for s in samples], ['ses-M006'])

    def test_missing_scans(self):
        self.assertEqual(self.task(make_patient("sub-ADNI007S0007", [])),[])

if __name__ == "__main__":
    unittest.main()
