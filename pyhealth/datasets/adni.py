"""
Authors: Anna Clark (GTID: aclark339) and Ananya Kulkarni (GTID: akulkarni351)
Paper: On the design of convolutional neural networks for automatic detection of
    Alzheimer's disease (Liu et al., 2019)
Paper Link: https://arxiv.org/abs/1911.03740
Description: ADNI T1-weighted brain MRI dataset
"""

import os
import pandas as pd
from pyhealth.datasets.base_dataset import BaseDataset
from typing import Optional

def build_records(tsv_path: str, caps_dir: str ="ADNI_PROCESSED",
                  records_csv: str = "adni-metadata-pyhealth.csv") -> pd.DataFrame:
    """Write dataset records to a csv.

    Args:
        tsv_path: Path to the tsv file
        caps_dir: Directory containing the preprocessed data
        records_csv: Path of the csv to write

    Examples:
        >>> from pyhealth.datasets.adni import build_records
        >>> build_records( # doctest: +SKIP
        ...     "./Adni_dx.tsv",
        ...     "./ADNI_processed",
        ...     "./adni-metadata-pyhealth.csv"
        ... )
        """
    if not os.path.isfile(tsv_path):
        raise FileNotFoundError(f"Diagnosis TSV not found: {tsv_path}")
    caps_dir = os.path.abspath(caps_dir)

    if not os.path.isdir(caps_dir):
        raise FileNotFoundError(f"Processed data path does not exist: {caps_dir}")

    records = pd.read_csv(tsv_path, sep="\t").dropna(subset=['diagnosis'])
    records["image_path"] = records.apply(
        lambda r: os.path.join(
            caps_dir, "subjects", r.participant_id, r.session_id,
            "t1", "spm", "segmentation", "normalized_space",
            f"{r.participant_id}_{r.session_id}_space-Ixi549Space_T1w.nii.gz"),
            axis=1)

    existing_mri = records["image_path"].map(os.path.isfile)
    if not existing_mri.any():
        raise ValueError(f"No MRI files found under {caps_dir}.")

    records = records[["participant_id", "session_id", "diagnosis", "image_path"]]
    records.to_csv(records_csv, index=False)
    return records

class ADNIDataset(BaseDataset):
    """Alzheimer's Disease Neuroimaging Initiative (ADNI) dataset.

    Loads ADNI mri files and patient diagnostic data. Assumes the data was downloaded
    from ADNI, converted to BIDS format, and processed with tissue segmentation and
    spatial normalization. Clinica is recommended for this preprocessing.

    Getting the data:
        - Dataset Source (requires registration and access request):
                https://adni.loni.usc.edu/data-samples/adni-data/
        - Converter source: https://aramislab.paris.inria.fr/clinica/docs/public/dev/
        - Access: Must register and request ADNI dataset access/approval from the Image
                and Data Archive (IDA). Clinica access is open, no account needed.
        - Download: In Advanced Image Search, select ADNI 1, ADNI GO and ADNI2, all
                image types, and the MRI Modality. Search, select all, and select Add to
                Collection, then download the data from your collection.
        - Clinica conversion:
            clinica -v convert adni-to-bids './ADNI_data' './Clinical_data' \
                './ADNI_converted' -m T1
        - Clinica preprocessing:
            clinica run t1-volume './ADNI_converted' './ADNI_processed' 'TRAIN' \
                -tsv './Train_ADNI.tsv' -wd './WD_train' -np 10

    Args:
        root: Directory to contain adni-metadata-pyhealth.csv
        tsv_filepath: Directory containing the tsv file
        tsv_filename: tsv filename
        processed_data_path: Directory containing the preprocessed data
        config_path: Directory containing dataset yaml
        num_workers: number of workers

    Examples:
        >>> from pyhealth.datasets.adni import ADNIDataset
        >>> dataset = ADNIDataset( # doctest: +SKIP
        ...     root='./adni',
        ...     tsv_filepath= './adni',
        ...    processed_data_path= './ADNI_processed'
        ... )
        >>> dataset.stats()  # doctest: +SKIP
    """
    default_table = "scans"

    def __init__(self,
                 root: str,
                 tsv_filepath: str,
                 tsv_filename: str = "ADNI_dx.tsv",
                 processed_data_path: str = "ADNI_PROCESSED",
                 config_path: Optional[str] = None,
                 num_workers: int = 1,
                 ):
        if config_path is None:
            config_path = os.path.join(os.path.dirname(__file__),"configs", "adni.yaml")

        os.makedirs(root, exist_ok=True)

        build_records(os.path.join(tsv_filepath, tsv_filename), processed_data_path,
                      os.path.join(root,"adni-metadata-pyhealth.csv"))

        super().__init__(
            root=root,
            tables = [self.default_table],
            dataset_name = "adni",
            config_path = config_path,
            num_workers=num_workers,
        )

