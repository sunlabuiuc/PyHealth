import os
import shutil
import tempfile
import numpy as np
import pandas as pd
try:
    import nibabel as nib
except ImportError:  # pragma: no cover - test env installs the extra
    nib = None
import unittest
from pyhealth.datasets.adni import ADNIDataset

@unittest.skipUnless(nib is not None, "nibabel is not installed")
class TestADNIDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_dir = tempfile.mkdtemp()
        pids = [
            'sub-ADNI001S0001',
            'sub-ADNI001S0001',
            'sub-ADNI002S0002',
            'sub-ADNI003S0003',
            'sub-ADNI003S0004']
        sess_ids = ['ses-M000',
                    'ses-M001',
                    'ses-M002',
                    'ses-M003',
                    'ses-M004']

        # Create synthetic tsv of patients
        syn_tsv_df = pd.DataFrame({
            "participant_id": pids,
            "session_id": sess_ids,
            "diagnosis": ['CN', 'MCI', 'AD', 'CN', None],
            "mmse": [15.0, 18.0, 21.0, 24.0, 27.0],
            "cdr": [0.0, 0.5, 0.5, 1.0, 1.0],
            "cdr_sb": [0.0, 2.5, 0.5, 0.75, 10.0],
            "age": [69.9, 74.9, 79.9, 84.9, 89.9],
            "examination_date": [
                '2006-06-06',
                '2007-07-07',
                '2008-08-08',
                '2009-09-09',
                '2010-10-10'
            ],
            "earliest_time": [
                '2006-01-01',
                '2007-02-02',
                '2008-03-03',
                '2009-04-04',
                '2010-05-05'
            ],
            "age_rounded": [70.0, 75.0, 80.0, 85.0, 90.0]
        }).to_csv(os.path.join(cls.test_dir,'ADNI_dx.tsv'), sep="\t", index=False)

        # Create synthetic nii.gz image files
        for i in range(len(pids)):
            pid = pids[i]
            session_id = sess_ids[i]
            filepath=os.path.join(
                cls.test_dir,
                'subjects',
                pid,session_id,
                't1',
                'spm',
                'segmentation',
                'normalized_space'
            )
            os.makedirs(filepath, exist_ok=True)

            syn_array = np.random.rand(16, 16, 16).astype(np.float32)
            img = nib.Nifti1Image(syn_array, np.eye(4))
            filename = f"{pid}_{session_id}_space-Ixi549Space_T1w.nii.gz"
            nib.save(
                img, os.path.join(filepath,filename)
            )

        cls.dataset = ADNIDataset(
            root=cls.test_dir, tsv_filepath=cls.test_dir, processed_data_path=cls.test_dir
        )
        cls.metadata = pd.read_csv(
            os.path.join(cls.test_dir, "adni-metadata-pyhealth.csv")
        )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.test_dir)

    # Add Test Cases here
    def test_num_participants(self):
        self.assertEqual(len(self.dataset.unique_patient_ids), 3)

    # Test loading synth data
    def test_metadata_written(self):
        self.assertTrue(os.path.isfile(
            os.path.join(self.test_dir, "adni-metadata-pyhealth.csv")
        ))

    def test_patients_loaded(self):
        self.assertEqual(set(self.dataset.unique_patient_ids),
                         {'sub-ADNI001S0001','sub-ADNI002S0002','sub-ADNI003S0003'})

    # Test parsing
    def test_metadata_columns(self):
        self.assertEqual(
            list(self.metadata.columns),
            ['participant_id','session_id','diagnosis','image_path']
        )

    def test_num_events_per_patient(self):
        patient_event_counts = {}
        for patient in self.dataset.unique_patient_ids:
            patient_event_counts[patient] = (
                len(self.dataset.get_patient(patient).get_events(event_type='scans'))
            )
        self.assertEqual(
            patient_event_counts,
            {'sub-ADNI001S0001':2,'sub-ADNI002S0002':1,'sub-ADNI003S0003':1}
        )

    # Test output shapes
    def test_metadata_shape(self):
        self.assertEqual(self.metadata.shape, (4, 4))

    def test_event_table_shape(self):
        events = self.dataset.global_event_df.collect()
        self.assertEqual(events.height, 4)

    def test_image_shapes(self):
        for path in self.metadata.image_path:
            self.assertEqual(nib.load(path).shape, (16, 16, 16))

    # Test edge cases
    def test_missing_diagnosis_dropped(self):
        self.assertEqual(len(self.metadata), 4)
        self.assertNotIn('sub-ADNI003S0004',set(self.metadata.participant_id))

    # Test input mapped to output
    def test_row_to_event(self):
        events = self.dataset.get_patient('sub-ADNI002S0002').get_events(event_type='scans')
        self.assertEqual(len(events),1)
        self.assertEqual(events[0].session_id,'ses-M002')
        self.assertEqual(events[0].diagnosis, 'AD')

if __name__ == "__main__":
    unittest.main()
