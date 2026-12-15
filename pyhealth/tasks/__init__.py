from .abide_classification import (
    ABIDEAutismClassification as ABIDEAutismClassification,
)
from .acuity_mimic4 import ICUAcuityMIMIC4 as ICUAcuityMIMIC4
from .base_task import BaseTask
from .bciiv2a_left_right_imagery import (
    BCIIV2aLeftRightImagery as BCIIV2aLeftRightImagery,
)
from .bciiv2a_motor_imagery import (
    BCIIV2aMotorImageryClassification as BCIIV2aMotorImageryClassification,
)
from .bcss_tile_classification import (
    BCSSTileClassification as BCSSTileClassification,
)
from .bcss_tissue_segmentation import (
    BCSSTissueSegmentation as BCSSTissueSegmentation,
)
from .base_task import BaseTask
from .cdc_covid_mortality import (
    CDCCOVIDMortalityPrediction as CDCCOVIDMortalityPrediction,
)
from .task_card import (
    DIRECTIONS as DIRECTIONS,
    FeatureInfo as FeatureInfo,
    TaskCard as TaskCard,
)
from .benchmark_ehrshot import BenchmarkEHRShot
from .bmd_hs_disease_classification import BMDHSDiseaseClassification
from .brain_tumor_mri_classification import (
    BrainTumorMRIClassification as BrainTumorMRIClassification,
)
from .cancer_survival import CancerMutationBurden, CancerSurvivalPrediction
from .cardiology_detect import (
    CardiologyDetection as CardiologyDetection,
)
from .cardiology_detect import (
    cardiology_isAD_fn,
    cardiology_isAR_fn,
    cardiology_isBBBFB_fn,
    cardiology_isCD_fn,
    cardiology_isWA_fn,
)
from .cbis_ddsm_abnormality_classification import (
    CBISDDSMAbnormalityClassification as CBISDDSMAbnormalityClassification,
)
from .cbis_ddsm_classification import (
    CBISDDSMBIRADSClassification as CBISDDSMBIRADSClassification,
)
from .cbis_ddsm_classification import (
    CBISDDSMPathologyClassification as CBISDDSMPathologyClassification,
)
from .cbis_ddsm_density_classification import (
    CBISDDSMDensityClassification as CBISDDSMDensityClassification,
)
from .climb_ecg import (
    CLIMB_ECG_CLASSES as CLIMB_ECG_CLASSES,
    CLIMBECGClassification as CLIMBECGClassification,
    read_climb_ecg_splits as read_climb_ecg_splits,
)
from .chestxray14_binary_classification import ChestXray14BinaryClassification
from .isic2019_classification import (
    ISIC2019Classification as ISIC2019Classification,
)
from .chestxray14_multilabel_classification import ChestXray14MultilabelClassification
from .mimic_cxr_study_classification import (
    MIMICCXRStudyClassification as MIMICCXRStudyClassification,
)
from .ham10000_classification import (
    HAM10000Classification as HAM10000Classification,
)
from .ph2_artifact_classification import (
    PH2ArtifactClassification as PH2ArtifactClassification,
)
from .chaos_segmentation import (
    CHAOSAbdominalSegmentationCTMRI as CHAOSAbdominalSegmentationCTMRI,
)
from .chaos_segmentation import (
    CHAOSAbdominalSegmentationMRIonly as CHAOSAbdominalSegmentationMRIonly,
)
from .chaos_segmentation import (
    CHAOSLiverSegmentationCTMRI as CHAOSLiverSegmentationCTMRI,
)
from .chaos_segmentation import (
    CHAOSLiverSegmentationCTonly as CHAOSLiverSegmentationCTonly,
)
from .chaos_segmentation import (
    CHAOSLiverSegmentationMRIonly as CHAOSLiverSegmentationMRIonly,
)
from .chapman_shaoxing_classification import (
    ChapmanShaoxingSNOMEDClassification as ChapmanShaoxingSNOMEDClassification,
)
from .chapman_shaoxing_classification import (
    ChapmanShaoxingSuperclassClassification as ChapmanShaoxingSuperclassClassification,
)
from .chestxray14_binary_classification import ChestXray14BinaryClassification
from .chestxray14_multilabel_classification import ChestXray14MultilabelClassification
from .competing_risks import CompetingRisksPreprocessor as CompetingRisksPreprocessor
from .competing_risks_pbc import CompetingRisksPBC as CompetingRisksPBC
from .clinical_presence_mortality_mimic3 import (
    ClinicalPresenceMortalityMIMIC3 as ClinicalPresenceMortalityMIMIC3,
)
from .covid19_cxr_classification import COVID19CXRClassification
from .covid19_cxr_generation import (
    COVID19CXRImageGeneration as COVID19CXRImageGeneration,
)
from .covid_blues_classification import (
    COVIDBLUESFrameClassification as COVIDBLUESFrameClassification,
)
from .covid_blues_severity import (
    COVIDBLUESSeverityClassification as COVIDBLUESSeverityClassification,
)
from .dearllm_mortality import (
    DearLLMMortalityPredictionMIMIC3 as DearLLMMortalityPredictionMIMIC3,
)
from .dearllm_mortality import (
    DearLLMMortalityPredictionMIMIC4 as DearLLMMortalityPredictionMIMIC4,
)
from .ptbxl_multilabel_classification import PTBXLMultilabelClassification as PTBXLMultilabelClassification
from .ptbxl_label_group_classification import (
    PTBXLLabelGroupClassification as PTBXLLabelGroupClassification,
)
from .ptbxl_heartlang import PTBXLHeartLangClassification as PTBXLHeartLangClassification
from .cpsc2018_heartlang import (
    CPSC2018HeartLangClassification as CPSC2018HeartLangClassification,
)
from .ptbxl_heartbeat import PTBXLHeartbeatMI as PTBXLHeartbeatMI
from .chapman_shaoxing_classification import (
    ChapmanShaoxingSNOMEDClassification as ChapmanShaoxingSNOMEDClassification,
    ChapmanShaoxingSuperclassClassification as ChapmanShaoxingSuperclassClassification,
)
from .chapman_heartlang import (
    ChapmanShaoxingHeartLangClassification as ChapmanShaoxingHeartLangClassification,
)
from .physionet2012_mortality import (
    PhysioNet2012Mortality as PhysioNet2012Mortality,
    physionet2012_mortality_statistics as physionet2012_mortality_statistics,
    split_by_record_ids as split_by_record_ids,
)
from .physionet2012_forecasting import (
    PhysioNet2012Forecasting as PhysioNet2012Forecasting,
    physionet2012_benchmark_split as physionet2012_benchmark_split,
    physionet2012_statistics as physionet2012_statistics,
)
from .signal_forecasting import (
    PTBXL_LEADS as PTBXL_LEADS,
    SLEEPEDF_CHANNELS as SLEEPEDF_CHANNELS,
    PTBXLForecasting as PTBXLForecasting,
    SleepEDFForecasting as SleepEDFForecasting,
)
from .polyp_detection import PolypDetection as PolypDetection
from .physionet2012_inhospital_mortality import (
    PhysioNet2012InHospitalMortality as PhysioNet2012InHospitalMortality,
    build_mortality_sample as build_mortality_sample,
    physionet2012_normalization as physionet2012_normalization,
)
from .deid_ner import DeIDNERTask
from .delphi_trajectory import (
    DelphiTrajectoryMEDS as DelphiTrajectoryMEDS,
)
from .delphi_trajectory import (
    DelphiTrajectoryMIMIC4 as DelphiTrajectoryMIMIC4,
)
from .delphi_trajectory import (
    DelphiTrajectoryUKB as DelphiTrajectoryUKB,
)
from .dementia_classification_ahepa import (
    DementiaClassificationAHEPA as DementiaClassificationAHEPA,
)

# New exports must use the redundant `X as X` form: this module has no
# __all__, and the PR lint gate flags F401 on newly added import lines.
from .disease_progression_mimic4 import (
    DiseaseProgressionMIMIC4 as DiseaseProgressionMIMIC4,
)
from .dka import DKAPredictionMIMIC4, T1DDKAPredictionMIMIC4
from .drug_recommendation import (
    DrugRecommendationEICU,
    DrugRecommendationMIMIC3,
    DrugRecommendationMIMIC4,
    drug_recommendation_mimic3_fn,
    drug_recommendation_mimic4_fn,
    drug_recommendation_omop_fn,
)
from .drug_recommendation import (
    DrugRecommendationOMOP as DrugRecommendationOMOP,
)
from .ed_disposition_mimic4 import (
    ED_NOTE_DOMAINS as ED_NOTE_DOMAINS,
)
from .ed_disposition_mimic4 import (
    ED_OUTCOMES as ED_OUTCOMES,
)
from .ed_disposition_mimic4 import (
    EDDispositionMIMIC4 as EDDispositionMIMIC4,
)
from .ed_disposition_mimic4 import (
    EDOutcomesMIMIC4 as EDOutcomesMIMIC4,
)
from .eegbci import (
    EEGBCIPatternDiscovery as EEGBCIPatternDiscovery,
)
from .eegbci import (
    EEGMotorImageryEEGBCI as EEGMotorImageryEEGBCI,
)
from .ehr_cxr_mimic4 import (
    EHRCXRMortalityMIMIC4 as EHRCXRMortalityMIMIC4,
)
from .ehr_cxr_mimic4 import (
    EHRCXRPhenotypingMIMIC4 as EHRCXRPhenotypingMIMIC4,
)
from .prior_exam_preference import (
    PriorExamPreferenceTask as PriorExamPreferenceTask,
)
from .maestro_mortality_mimic4 import (
    MAESTROMortalityMIMIC4 as MAESTROMortalityMIMIC4,
)
from .ehr_foundation_model import (
    EHRFoundationModelTask as EHRFoundationModelTask,
)
from .ehr_foundation_model import (
    EventSource as EventSource,
)
from .ehr_text_serialization import (
    CodeDescriber as CodeDescriber,
)
from .ehr_text_serialization import (
    EHRTextSerializationTask as EHRTextSerializationTask,
)
from .ehr_text_serialization import (
    serialize_ehr as serialize_ehr,
)
from .ethos_tasks import (
    EthosOutcomeMEDS as EthosOutcomeMEDS,
)
from .ethos_tasks import (
    EthosRolloutRule as EthosRolloutRule,
)
from .ethos_tasks import (
    EthosTimelineMEDS as EthosTimelineMEDS,
)
from .generate_ehr import (
    EHRCodeSetGenerationMIMIC3 as EHRCodeSetGenerationMIMIC3,
)
from .generate_ehr import (
    EHRCodeSetGenerationMIMIC4 as EHRCodeSetGenerationMIMIC4,
)
from .generate_ehr import (
    EHRGenerationMIMIC3,
    EHRGenerationMIMIC4,
    decode_dataset,
    to_evaluation_dataframe,
)
from .generate_ehr import (
    EHRSequenceGenerationMIMIC3 as EHRSequenceGenerationMIMIC3,
)
from .generate_ehr import (
    EHRSequenceGenerationMIMIC4 as EHRSequenceGenerationMIMIC4,
)
from .ham10000_classification import (
    HAM10000Classification as HAM10000Classification,
)
from .iiic_seizure_classification import (
    EEGSeizureIIIC as EEGSeizureIIIC,
)
from .iiic_seizure_classification import (
    IIICSeizureClassification as IIICSeizureClassification,
)
from .in_hospital_mortality_meds import (
    InHospitalMortalityMEDS as InHospitalMortalityMEDS,
)
from .in_hospital_mortality_48h_mimic3 import (
    InHospitalMortality48hMIMIC3 as InHospitalMortality48hMIMIC3,
)
from .in_hospital_mortality_mimic4 import InHospitalMortalityMIMIC4
from .isic2019_classification import (
    ISIC2019Classification as ISIC2019Classification,
)
from .isic2020_melanoma_classification import (
    ISIC2020MelanomaClassification as ISIC2020MelanomaClassification,
)
from .jichi_davis_grading import JichiDavisGrading as JichiDavisGrading
from .kits23_classification import (
    KiTS23MalignancyClassification as KiTS23MalignancyClassification,
)
from .kits23_classification import (
    KiTS23MalignancySliceClassification as KiTS23MalignancySliceClassification,
)
from .kits23_segmentation import (
    KiTS23Segmentation as KiTS23Segmentation,
)
from .knowrare_mimic4 import (
    KnowRareICUMortalityMIMIC4 as KnowRareICUMortalityMIMIC4,
)
from .lab_nowcasting import (
    LabNowcasting as LabNowcasting,
)
from .lab_nowcasting import (
    LabNowcastingMIMIC3 as LabNowcastingMIMIC3,
)
from .lab_nowcasting import (
    LabNowcastingMIMIC4 as LabNowcastingMIMIC4,
)
from .lab_nowcasting import (
    lab_flag as lab_flag,
)
from .lab_event_time_mimic3 import LabEventTimeMIMIC3 as LabEventTimeMIMIC3
from .lndb_classification import (
    LNDbFindingClassification as LNDbFindingClassification,
)
from .lndb_texture import (
    LNDbTextureClassification as LNDbTextureClassification,
)
from .length_of_stay_prediction import (
    LengthOfStayPredictioneICU,
    LengthOfStayPredictionMIMIC3,
    LengthOfStayPredictionMIMIC4,
    LengthOfStayPredictionOMOP,
)
from .length_of_stay_stagenet_mimic4 import LengthOfStayStageNetMIMIC4
from .lndb_classification import (
    LNDbFindingClassification as LNDbFindingClassification,
)
from .lndb_texture import (
    LNDbTextureClassification as LNDbTextureClassification,
)
from .maestro_mortality_mimic4 import (
    MAESTROMortalityMIMIC4 as MAESTROMortalityMIMIC4,
)
from .medical_coding import MIMIC3ICD9Coding
from .medical_transcriptions_classification import MedicalTranscriptionsClassification
from .mimic3_icd9_category_classification import (
    ICD9_CATEGORIES as ICD9_CATEGORIES,
    MIMIC3ICD9CategoryClassification as MIMIC3ICD9CategoryClassification,
    icd9_to_category as icd9_to_category,
)
from .medmod_decompensation_mimic4 import (
    MedModDecompensationMIMIC4 as MedModDecompensationMIMIC4,
)
from .patient_summarization_filter import (
    UnsupportedFactFilter as UnsupportedFactFilter,
)
from .patient_summarization_mimic4 import (
    PatientSummarizationMIMIC4 as PatientSummarizationMIMIC4,
)
from .meds_outcome_tasks import (
    HospitalReadmissionMEDS as HospitalReadmissionMEDS,
)
from .meds_outcome_tasks import (
    ICUAdmissionMEDS as ICUAdmissionMEDS,
)
from .meds_outcome_tasks import (
    ProlongedLengthOfStayMEDS as ProlongedLengthOfStayMEDS,
)
from .ethos_tasks import (
    EthosOutcomeMEDS as EthosOutcomeMEDS,
    EthosRolloutRule as EthosRolloutRule,
    EthosTimelineMEDS as EthosTimelineMEDS,
)
from .evicare_diagnosis import (
    CCSMapping as CCSMapping,
    EviCareDiagnosisPredictionMIMIC3 as EviCareDiagnosisPredictionMIMIC3,
    EviCareDiagnosisPredictionMIMIC4 as EviCareDiagnosisPredictionMIMIC4,
)
from .msd_segmentation import MSDSegmentationTask as MSDSegmentationTask
from .next_visit_diagnosis_prediction import (
    NextVisitDiagnosisPredictionMIMIC3 as NextVisitDiagnosisPredictionMIMIC3,
    NextVisitDiagnosisPredictionMIMIC4 as NextVisitDiagnosisPredictionMIMIC4,
)
from .medical_transcriptions_classification import MedicalTranscriptionsClassification
from .mortality_prediction import (
    MortalityPredictionEICU,
    MortalityPredictionEICU2,
    MortalityPredictionMIMIC3,
    MortalityPredictionMIMIC4,
    MortalityPredictionOMOP,
    MultimodalMortalityPredictionMIMIC3,
    MultimodalMortalityPredictionMIMIC4,
)
from .survival_metabric import (
    MetabricSurvivalPrediction as MetabricSurvivalPrediction,
)
from .survival_mimic4 import InHospitalSurvivalMIMIC4 as InHospitalSurvivalMIMIC4
from .acuity_mimic4 import ICUAcuityMIMIC4 as ICUAcuityMIMIC4
from .survival_preprocess_support2 import SurvivalPreprocessSupport2
from .survival_time_to_event import (
    SurvivalTimeToEventGBSG as SurvivalTimeToEventGBSG,
)
from .survival_time_to_event import (
    SurvivalTimeToEventSupport2 as SurvivalTimeToEventSupport2,
)
from .multi_event_survival_rotterdam import (
    MultiEventSurvivalRotterdam as MultiEventSurvivalRotterdam,
)
from .mortality_prediction_stagenet_mimic4 import (
    MortalityPredictionStageNetMIMIC4,
)
from .msd_segmentation import MSDSegmentationTask as MSDSegmentationTask
from .next_visit_diagnosis_prediction import (
    NextVisitDiagnosisPredictionMIMIC3 as NextVisitDiagnosisPredictionMIMIC3,
)
from .next_visit_diagnosis_prediction import (
    NextVisitDiagnosisPredictionMIMIC4 as NextVisitDiagnosisPredictionMIMIC4,
)
from .pad_ufes_20_classification import (
    PADUFES20Classification as PADUFES20Classification,
)
from .pmdata_stress_detection import PMDataStressDetection as PMDataStressDetection
from .patient_linkage import patient_linkage_mimic3_fn
from .patient_linkage_mimic3 import PatientLinkageMIMIC3Task
from .physionet2012_forecasting import (
    PhysioNet2012Forecasting as PhysioNet2012Forecasting,
)
from .physionet2012_forecasting import (
    physionet2012_benchmark_split as physionet2012_benchmark_split,
)
from .physionet2012_forecasting import (
    physionet2012_statistics as physionet2012_statistics,
)
from .ptbxl_71_scp import (
    PTBXLDiagnosticSCPClassification as PTBXLDiagnosticSCPClassification,
)
from .ptbxl_heartbeat import PTBXLHeartbeatMI as PTBXLHeartbeatMI
from .ptbxl_heartlang import (
    PTBXLHeartLangClassification as PTBXLHeartLangClassification,
)
from .ptbxl_multilabel_classification import (
    PTBXLMultilabelClassification as PTBXLMultilabelClassification,
)
from .readmission_prediction import (
    ReadmissionPredictionEICU,
    ReadmissionPredictionMIMIC3,
    ReadmissionPredictionMIMIC4,
    ReadmissionPredictionOMOP,
)
from .rsna_pneumonia_classification import (
    RSNAPneumoniaClassification as RSNAPneumoniaClassification,
)
from .seizure_detection_chbmit import (
    SeizureDetectionCHBMIT as SeizureDetectionCHBMIT,
)
from .seizure_detection_helsinki import (
    SeizureDetectionHelsinki as SeizureDetectionHelsinki,
)
from .sleep_staging import (
    sleep_staging_isruc_fn,
    sleep_staging_shhs_fn,
    sleep_staging_sleepedf_fn,
)
from .sleep_staging_ear_eeg import (
    SleepStagingEarEEG as SleepStagingEarEEG,
)
from .sleep_staging_hmc import SleepStagingHMC as SleepStagingHMC
from .sleep_staging_isruc import SleepStagingISRUC as SleepStagingISRUC
from .sleep_staging_isruc import (
    SleepStagingSequenceISRUC as SleepStagingSequenceISRUC,
)
from .sleep_staging_nsrr import SleepStagingCardioRespiratory  # noqa: F401
from .sleep_staging_v2 import (
    SleepStagingSequenceSleepEDF as SleepStagingSequenceSleepEDF,
)
from .shhs_multimodal_sleep_staging import (
    SHHSMultimodalSleepStaging as SHHSMultimodalSleepStaging,
)
from .sleep_staging_hmc import SleepStagingHMC as SleepStagingHMC
from .temple_university_EEG_tasks import (
    EEGEventsTUEV,
    EEGAbnormalTUAB
)
from .seizure_detection_helsinki import (
    SeizureDetectionHelsinki as SeizureDetectionHelsinki,
)
from .seizure_detection_chbmit import (
    SeizureDetectionCHBMIT as SeizureDetectionCHBMIT,
)
from .sleep_staging_ear_eeg import (
    SleepStagingEarEEG as SleepStagingEarEEG,
)
from .dementia_classification_ahepa import (
    DementiaClassificationAHEPA as DementiaClassificationAHEPA,
)
from .sleep_staging_v2 import SleepStagingSleepEDF
from .soz_localization_hup import (
    SOZLocalizationHUP as SOZLocalizationHUP,
)
from .survival_metabric import (
    MetabricSurvivalPrediction as MetabricSurvivalPrediction,
)
from .sleep_staging_dreamt import (
    SleepStagingDREAMT as SleepStagingDREAMT
)
from .nhanes_mortality_prediction import (
    NHANESMortalityPrediction as NHANESMortalityPrediction,
)
from .eegbci import (
    EEGBCIPatternDiscovery as EEGBCIPatternDiscovery,
    EEGMotorImageryEEGBCI as EEGMotorImageryEEGBCI,
)
from .survival_mimic4 import InHospitalSurvivalMIMIC4 as InHospitalSurvivalMIMIC4
from .survival_preprocess_support2 import SurvivalPreprocessSupport2
from .survival_time_to_event import (
    SurvivalTimeToEventGBSG as SurvivalTimeToEventGBSG,
)
from .survival_time_to_event import (
    SurvivalTimeToEventSupport2 as SurvivalTimeToEventSupport2,
)
from .task_card import (
    DIRECTIONS as DIRECTIONS,
)
from .task_card import (
    FeatureInfo as FeatureInfo,
)
from .task_card import (
    TaskCard as TaskCard,
)
from .tcga_survival_prediction import TCGASurvivalPrediction as TCGASurvivalPrediction
from .temple_university_EEG_tasks import EEGAbnormalTUAB, EEGEventsTUEV
from .value_set_completion import (
    ValueSetCompletion as ValueSetCompletion,
)
from .value_set_completion import (
    build_retrieval_index as build_retrieval_index,
)
from .value_set_pair_classification import (
    ValueSetPairClassification as ValueSetPairClassification,
)
from .value_set_pair_classification import (
    build_hybrid_retrieval_index as build_hybrid_retrieval_index,
)
from .wesad import WESADStressClassification as WESADStressClassification
from .variant_classification import (
    MutationPathogenicityPrediction,
    VariantClassificationClinVar,
)
from .yaib_eicu import (
    YAIBAKIEICU as YAIBAKIEICU,
)
from .yaib_eicu import (
    YAIBKidneyFunctionEICU as YAIBKidneyFunctionEICU,
)
from .yaib_eicu import (
    YAIBLengthOfStayEICU as YAIBLengthOfStayEICU,
)
from .yaib_eicu import (
    YAIBMortalityEICU as YAIBMortalityEICU,
)
from .yaib_eicu import (
    YAIBSepsisEICU as YAIBSepsisEICU,
)
from .yaib_mimic3 import (
    YAIBAKIMIMIC3 as YAIBAKIMIMIC3,
)
from .yaib_mimic3 import (
    YAIBKidneyFunctionMIMIC3 as YAIBKidneyFunctionMIMIC3,
)
from .yaib_mimic3 import (
    YAIBLengthOfStayMIMIC3 as YAIBLengthOfStayMIMIC3,
)
from .yaib_mimic3 import (
    YAIBMortalityMIMIC3 as YAIBMortalityMIMIC3,
)
from .yaib_mimic3 import (
    YAIBSepsisMIMIC3 as YAIBSepsisMIMIC3,
)
from .yaib_mimic4 import (
    YAIBAKIMIMIC4 as YAIBAKIMIMIC4,
)
from .yaib_mimic4 import (
    YAIBKidneyFunctionMIMIC4 as YAIBKidneyFunctionMIMIC4,
)
from .yaib_mimic4 import (
    YAIBLengthOfStayMIMIC4 as YAIBLengthOfStayMIMIC4,
)
from .yaib_mimic4 import (
    YAIBMortalityMIMIC4 as YAIBMortalityMIMIC4,
)
from .yaib_mimic4 import (
    YAIBSepsisMIMIC4 as YAIBSepsisMIMIC4,
)

from .yaib_eicu import (
    YAIBAKIEICU as YAIBAKIEICU,
    YAIBKidneyFunctionEICU as YAIBKidneyFunctionEICU,
    YAIBLengthOfStayEICU as YAIBLengthOfStayEICU,
    YAIBMortalityEICU as YAIBMortalityEICU,
    YAIBSepsisEICU as YAIBSepsisEICU,
)
from .ptbxl_71_scp import PTBXLAllDiagnosticClassification as PTBXLAllDiagnosticClassification

from .tpc_eicu import TPCLengthOfStayEICU as TPCLengthOfStayEICU
from .tpc_day_one import TPCDayOne as TPCDayOne

from .tcga_survival_prediction import TCGASurvivalPrediction as TCGASurvivalPrediction
from .query_focused_ehr import QueryFocusedEHRTask as QueryFocusedEHRTask
from .vasopressor_onset_mimic3 import VasopressorOnsetMIMIC3 as VasopressorOnsetMIMIC3
from .vasopressor_onset_mimic4 import VasopressorOnsetMIMIC4 as VasopressorOnsetMIMIC4
from .short_term_survival import (
    ShortTermSurvivalMIMIC3 as ShortTermSurvivalMIMIC3,
)

def __getattr__(name: str):
    if name == "MPFClinicalPredictionTask":
        from .mpf_clinical_prediction import MPFClinicalPredictionTask

        return MPFClinicalPredictionTask
    if name == "MITBIHAnomalyDetection":
        from .mitbih import MITBIHAnomalyDetection

        return MITBIHAnomalyDetection
    if name == "PTBXLSuperclassClassification":
        from .ptbxl import PTBXLSuperclassClassification

        return PTBXLSuperclassClassification
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
