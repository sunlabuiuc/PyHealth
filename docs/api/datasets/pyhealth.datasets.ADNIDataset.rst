pyhealth.datasets.ADNIDataset
===================================

Dataset is available at https://adni.loni.usc.edu/

Preprocessing: https://aramislab.paris.inria.fr/clinica/docs/public/dev/

**Dataset Access and Download** (ADNI)

The Alzheimer's Disease Neuroimaging Initiative (ADNI) Database is a collection of clinical and imaging data used for
neuroscience research and development for the study of Alzheimer's Disease.

Access is restricted and must be requested from the Image and Data Archive (IDA).

From the IDA advanced download, select phases ADNI1, ADNI2, and ADNIGO, select the MRI modality, select all image types
and download. Also download ADNI clinical data.


**Conversion and preprocessing** (Clinica)

The ADNIDataset assumes that the downloaded MRI files have been converted to BIDS format and undergone T1 preprocessing.
A diagnosis TSV containing participant ids, session ids and corresponding diagnoses is also required. Clinica offers
adni-to-bids and t1-volume which can be used for this preprocessing.

.. code-block:: bash

    clinica -v convert adni-to-bids ./ADNI_data ./Clinical_data ./ADNI_converted -m T1
    clinica run t1-volume ./ADNI_converted ./ADNI_processed ADNI_dx -tsv ./participants.tsv -wd ./WD -np 8


Each folder ``sub-ADNIXXXXXXXX`` represents a patient and contains several ``ses-MXXX`` session folders which contain the
preprocessed MRI NIfTI images. Each session represents one patient visit and its scan.

The dataset writes one metadata row per MRI.

**root layout**

.. code-block:: text

    ADNI/
        ADNI_dx.tsv
        adni-metadata-pyhealth.csv
        ADNI_processed/
            subjects/
                sub-ADNIXXXSXXXX/
                    ses-M000/
                        t1/spm/segmentation/normalized_space/
                            sub-ADNIXXXSXXXX_ses-M000_space-Ixi549Space_T1w.nii.gz
                    ses-M006/
                        t1/spm/segmentation/normalized_space/
                            sub-ADNIXXXSXXXX_ses-M006_space-Ixi549Space_T1w.nii.gz
                sub-ADNIXXXSXXXX/
                    ses-M000/
                        ...

API Reference
-------------

.. autoclass:: pyhealth.datasets.ADNIDataset
    :members:
    :undoc-members:
    :show-inheritance:
