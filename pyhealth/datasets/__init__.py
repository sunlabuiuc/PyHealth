def _removed_1x_class(name: str, replacement: str) -> type:
    """Builds a placeholder for a PyHealth 1.x class removed in 2.0.

    The name stays importable so old imports load, but creating an instance
    (or an instance of a subclass) raises at once with the 2.x replacement,
    instead of returning an object with none of its attributes set.

    Example:
        >>> from pyhealth.datasets import SampleEHRDataset
        >>> try:
        ...     SampleEHRDataset()
        ... except NotImplementedError as err:
        ...     print(str(err).split(";")[0])
        SampleEHRDataset was removed in PyHealth 2.0. Use SampleDataset \
(returned by BaseDataset.set_task) instead
    """

    def __init__(self, *args, **kwargs):
        docs = "https://pyhealth.readthedocs.io/en/latest/api/datasets.html"
        cls = type(self).__name__
        if cls != name:
            # An in-tree or user dataset still built on the 1.x base class
            # (e.g. SHHSDataset, MIMICExtractDataset). It never worked on 2.x: the stub set no
            # attributes and provided no set_task.
            raise NotImplementedError(
                f"{cls} is built on {name}, which was removed in PyHealth "
                f"2.0, so {cls} does not work yet. It needs porting to "
                f"{replacement}; see {docs}"
            )
        raise NotImplementedError(
            f"{name} was removed in PyHealth 2.0. Use {replacement} instead; "
            f"see {docs}"
        )

    return type(
        name,
        (),
        {
            "__init__": __init__,
            "__doc__": f"Removed in PyHealth 2.0; use {replacement}.",
        },
    )


BaseEHRDataset = _removed_1x_class("BaseEHRDataset", "BaseDataset")
BaseSignalDataset = _removed_1x_class("BaseSignalDataset", "BaseDataset")
SampleEHRDataset = _removed_1x_class(
    "SampleEHRDataset", "SampleDataset (returned by BaseDataset.set_task)"
)
SampleSignalDataset = _removed_1x_class(
    "SampleSignalDataset", "SampleDataset (returned by BaseDataset.set_task)"
)


from .base_dataset import BaseDataset
from .retinamnist import RetinaMNISTDataset as RetinaMNISTDataset
from .cdc_covid import CDCCOVIDDataset as CDCCOVIDDataset
from .tmed2 import TMED2Dataset as TMED2Dataset
from .pbc import PBCDataset as PBCDataset
from .imaging.patches import PatchDataset as PatchDataset
from .imaging.stats import (
    compute_foreground_intensity_stats as compute_foreground_intensity_stats,
)
from .bcss import BCSSDataset as BCSSDataset
from .cardiology import CardiologyDataset
from .ccep_ecog import CCEPECoGDataset as CCEPECoGDataset
from .brain_tumor_mri import BrainTumorMRIDataset as BrainTumorMRIDataset
from .chaos import CHAOSDataset as CHAOSDataset
from .chest_imagenome import ChestImaGenomeDataset as ChestImaGenomeDataset
from .tabular_survival import FLChainDataset as FLChainDataset
from .tabular_survival import NWTCODataset as NWTCODataset
from .tabular_survival import MGUS2Dataset as MGUS2Dataset
from .tabular_survival import PBCRDataset as PBCRDataset
from .chestxray14 import ChestXray14Dataset
from .ham10000 import HAM10000Dataset as HAM10000Dataset
from .ph2 import PH2Dataset as PH2Dataset
from .polyp import (
    POLYP_TEST_SETS as POLYP_TEST_SETS,
    PolypDataset as PolypDataset,
)
from .clinvar import ClinVarDataset
from .cosmic import COSMICDataset
from .gwas_proxy_sim import GWASProxySimDataset as GWASProxySimDataset
from .risk_progression_sim import (
    RiskProgressionSimDataset as RiskProgressionSimDataset,
)
from .covid19_cxr import COVID19CXRDataset
from .isic2019 import ISIC2019Dataset as ISIC2019Dataset
from .ptbxl import PTBXLDataset as PTBXLDataset
from .covid_blues import COVIDBLUESDataset as COVIDBLUESDataset
from .pooled import PooledDataset as PooledDataset
from .chapman_shaoxing import ChapmanShaoxingDataset as ChapmanShaoxingDataset
from .physionet2012 import PhysioNet2012Dataset as PhysioNet2012Dataset
from .physionet2019 import PhysioNet2019Dataset as PhysioNet2019Dataset
from .pmdata import PMDataDataset as PMDataDataset
from .dreamt import DREAMTDataset
from .ehrshot import EHRShotDataset
from .eicu import eICUDataset
from .seer import SEERDataset as SEERDataset
from .hirid import HIRIDDataset as HIRIDDataset
from .isruc import ISRUCDataset
from .hmc import HMCDataset as HMCDataset
from .medical_transcriptions import MedicalTranscriptionsDataset
from .medlingo import MedLingoDataset as MedLingoDataset
from .mednli import MedNLIDataset as MedNLIDataset
from .mednli import MedNLIOfficialSplit as MedNLIOfficialSplit
from .msd import (
    MSDHippocampusDataset as MSDHippocampusDataset,
    MSDProstateDataset as MSDProstateDataset,
    MSDSegmentationDataset as MSDSegmentationDataset,
    MSDSpleenDataset as MSDSpleenDataset,
    MSDBrainTumourDataset as MSDBrainTumourDataset,
    MSDHeartDataset as MSDHeartDataset,
    MSDLiverDataset as MSDLiverDataset,
    MSDLungDataset as MSDLungDataset,
    MSDPancreasDataset as MSDPancreasDataset,
)
from .acdc import ACDCDataset as ACDCDataset
from .meds import MEDSDataset as MEDSDataset
from .metabric import MetabricDataset as MetabricDataset
from .rotterdam import RotterdamDataset as RotterdamDataset
from .mimic3 import MIMIC3Dataset
from .mimic4 import MIMIC4CXRDataset, MIMIC4Dataset, MIMIC4EHRDataset, MIMIC4NoteDataset
from .mimic4 import MIMIC4EDDataset as MIMIC4EDDataset
from .fhir import FHIRDataset, MIMIC4FHIR
from .lndb import LNDbDataset as LNDbDataset
from .mimicextract import MIMICExtractDataset
from .kits23 import KiTS23Dataset as KiTS23Dataset
from .omop import OMOPDataset
from .pad_ufes_20 import PADUFES20Dataset as PADUFES20Dataset
from .physionet_deid import PhysioNetDeIDDataset
from .jichi import JichiDRDataset as JichiDRDataset
from .rsna_pneumonia import RSNAPneumoniaDataset as RSNAPneumoniaDataset
from .cbis_ddsm import CBISDDSMDataset as CBISDDSMDataset
from .isic2020 import ISIC2020Dataset as ISIC2020Dataset
from .cmmd import CMMDDataset as CMMDDataset
from .sample_dataset import SampleBuilder, SampleDataset, create_sample_dataset
from .abide import ABIDEDataset as ABIDEDataset
from .shhs import SHHSDataset
from .sleepedf import SleepEDFDataset
from .nsrr_sleep import NSRRSleepDataset as NSRRSleepDataset
from .wesad import WESADDataset as WESADDataset
from .bmd_hs import BMDHSDataset
from .support2 import Support2Dataset
from .tadpole import TADPOLEDataset as TADPOLEDataset
from .synthea_csv import SyntheaCSVDataset as SyntheaCSVDataset
from .ukbiobank import UKBiobankDataset as UKBiobankDataset
from .tcga_prad import TCGAPRADDataset
from .vsac import VSACDataset as VSACDataset
from .splitter import (
    PatientSplit as PatientSplit,
    Split as Split,
    SubjectSplit as SubjectSplit,
    sample_balanced,
    split_by_patient,
    split_by_patient_conformal,
    split_by_patient_conformal_tuh,
    split_by_patient_tuh,
    split_by_sample,
    split_by_sample_conformal,
    split_by_sample_conformal_tuh,
    split_by_sample_tuh,
    split_by_strat_fold as split_by_strat_fold,
    split_by_subject as split_by_subject,
    split_by_visit,
    split_by_visit_conformal,
)
from .hf_splitter import (
    split_by_label as split_by_label,
    split_by_multilabel as split_by_multilabel,
)
from .gold_test_split import GoldTestSplit as GoldTestSplit
from .mimic4_imagenome import MIMIC4ImaGenomeDataset as MIMIC4ImaGenomeDataset
from .medmod_mimic4 import (
    MedModMIMIC4Dataset as MedModMIMIC4Dataset,
    MedModSplit as MedModSplit,
    split_by_medmod as split_by_medmod,
)
from .eegbci import EEGBCIDataset as EEGBCIDataset  # noqa: E402
from .ahepa_dementia import AHEPADementiaDataset as AHEPADementiaDataset
from .nch_sleep import NCHSleepDataset as NCHSleepDataset
from .chat import CHATDataset as CHATDataset
from .bciiv2a import BCICompetitionIV2aDataset as BCICompetitionIV2aDataset
from .hbn_eeg import HBNEEGDataset as HBNEEGDataset
from .hup_ieeg import HUPiEEGDataset as HUPiEEGDataset
from .iiic import IIICDataset as IIICDataset
from .mitbih import MITBIHAnomalyRatioSplit as MITBIHAnomalyRatioSplit
from .mitbih import MITBIHDataset as MITBIHDataset
from .tuab import TUABDataset
from .tuev import TUEVDataset
from .chbmit import CHBMITDataset as CHBMITDataset
from .helsinki_neonatal import HelsinkiNeonatalDataset as HelsinkiNeonatalDataset
from .eesm23 import EESM23Dataset as EESM23Dataset
from .tcga_rna_seq import TCGARNASeqDataset as TCGARNASeqDataset
from .nhanes import NHANESDataset as NHANESDataset
from .regensburg_pediatric_appendicitis import (
    RegensburgPediatricAppendicitisDataset as RegensburgPediatricAppendicitisDataset,
)
from .utils import (
    collate_fn_dict,
    collate_fn_dict_with_padding,
    get_dataloader,
    load_processors,
    save_processors,
)
from .collate import collate_temporal

from .gbsg import (
    GBSGDataset as GBSGDataset,
    prepare_gbsg_csv as prepare_gbsg_csv,
    gbsg_paper_time_transform as gbsg_paper_time_transform,
    gbsg_released_split_ids as gbsg_released_split_ids,
)
from .support2 import (
    support2_paper_time_transform as support2_paper_time_transform,
    support2_released_split_ids as support2_released_split_ids,
)
from .ppmi import (
    PPMIDataset as PPMIDataset,
    generate_synthetic_ppmi as generate_synthetic_ppmi,
    infer_ppmi_modality_columns as infer_ppmi_modality_columns,
    merge_ppmi_tables as merge_ppmi_tables,
    write_ppmi_fixture as write_ppmi_fixture,
)
