from .base_task import BaseTask
from .retinamnist_grading import RetinaMNISTGrading as RetinaMNISTGrading
from .ad_progression import ADProgressionPrediction as ADProgressionPrediction
from .labtop import LabTOPHiRIDTask as LabTOPHiRIDTask
from .cdc_covid_mortality import (
    CDCCOVIDMortalityPrediction as CDCCOVIDMortalityPrediction,
)
from .tmed2_as import TMED2AorticStenosis as TMED2AorticStenosis
from .task_card import (
    DIRECTIONS as DIRECTIONS,
    FeatureInfo as FeatureInfo,
    TaskCard as TaskCard,
)
from .competing_risks import CompetingRisksPreprocessor as CompetingRisksPreprocessor
from .competing_risks_pbc import CompetingRisksPBC as CompetingRisksPBC
from .seer_survival import SEERSurvivalPrediction as SEERSurvivalPrediction
from .survival_tabular import (
    SurvivalTimeToEventRotterdamOS as SurvivalTimeToEventRotterdamOS,
    CompetingRisksRotterdam as CompetingRisksRotterdam,
    CompetingRisksPBCR as CompetingRisksPBCR,
    CompetingRisksMGUS2 as CompetingRisksMGUS2,
    SurvivalTimeToEventRotterdamRFS as SurvivalTimeToEventRotterdamRFS,
    SurvivalTimeToEventPBCR as SurvivalTimeToEventPBCR,
    SurvivalTimeToEventFLChain as SurvivalTimeToEventFLChain,
    SurvivalTimeToEventNWTCO as SurvivalTimeToEventNWTCO,
    SurvivalTimeToEventTCGA as SurvivalTimeToEventTCGA,
)
from .seer_temporal_survival import (
    SEERTemporalSurvivalPrediction as SEERTemporalSurvivalPrediction,
)
from .benchmark_ehrshot import BenchmarkEHRShot
from .cancer_survival import CancerMutationBurden, CancerSurvivalPrediction
from .bmd_hs_disease_classification import BMDHSDiseaseClassification
from .cardiology_detect import (
    CardiologyDetection as CardiologyDetection,
    cardiology_isAD_fn,
    cardiology_isAR_fn,
    cardiology_isBBBFB_fn,
    cardiology_isCD_fn,
    cardiology_isWA_fn,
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
from .barttender_chestxray14 import (
    BarttenderChestXray14Classification as BarttenderChestXray14Classification,
)
from .ham10000_classification import (
    HAM10000Classification as HAM10000Classification,
)
from .ham10000_malignancy import (
    HAM10000MalignancyClassification as HAM10000MalignancyClassification,
)
from .ph2_artifact_classification import (
    PH2ArtifactClassification as PH2ArtifactClassification,
)
from .chaos_segmentation import (
    CHAOSAbdominalSegmentationCTMRI as CHAOSAbdominalSegmentationCTMRI,
    CHAOSAbdominalSegmentationMRIonly as CHAOSAbdominalSegmentationMRIonly,
    CHAOSLiverSegmentationCTMRI as CHAOSLiverSegmentationCTMRI,
    CHAOSLiverSegmentationCTonly as CHAOSLiverSegmentationCTonly,
    CHAOSLiverSegmentationMRIonly as CHAOSLiverSegmentationMRIonly,
)
from .brain_tumor_mri_classification import (
    BrainTumorMRIClassification as BrainTumorMRIClassification,
)
from .clinical_presence_mortality_mimic3 import (
    ClinicalPresenceMortalityMIMIC3 as ClinicalPresenceMortalityMIMIC3,
)
from .covid19_cxr_classification import COVID19CXRClassification
from .cross_site_mortality import CrossSiteNextAdmissionMortality as CrossSiteNextAdmissionMortality
from .covid19_cxr_generation import (
    COVID19CXRImageGeneration as COVID19CXRImageGeneration,
)
from .ptbxl_multilabel_classification import PTBXLMultilabelClassification as PTBXLMultilabelClassification
from .ptbxl_label_group_classification import (
    PTBXLLabelGroupClassification as PTBXLLabelGroupClassification,
)
from .ptbxl_reduced_lead_rhythm import PTBXLReducedLeadRhythm as PTBXLReducedLeadRhythm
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
from .physionet2019_sepsis import (
    PhysioNet2019Sepsis as PhysioNet2019Sepsis,
    physionet2019_sepsis_statistics as physionet2019_sepsis_statistics,
    split_by_hospital as split_by_hospital,
    summarize_physionet2019_cohort as summarize_physionet2019_cohort,
)
from .ptbxl_binary_classification import (
    PTBXLBinaryClassification as PTBXLBinaryClassification,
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
from .physionet2012_stepwise_mortality import (
    ORGAN_GROUPS as ORGAN_GROUPS,
    StepWiseMortality as StepWiseMortality,
    group_indices as group_indices,
)
from .deid_ner import DeIDNERTask
from .dka import DKAPredictionMIMIC4, T1DDKAPredictionMIMIC4
# New exports must use the redundant `X as X` form: this module has no
# __all__, and the PR lint gate flags F401 on newly added import lines.
from .disease_progression_mimic4 import (
    DiseaseProgressionMIMIC4 as DiseaseProgressionMIMIC4,
)
from .delphi_trajectory import (
    DelphiTrajectoryMEDS as DelphiTrajectoryMEDS,
    DelphiTrajectoryMIMIC4 as DelphiTrajectoryMIMIC4,
    DelphiTrajectoryUKB as DelphiTrajectoryUKB,
)
from .drug_recommendation import (
    DrugRecommendationEICU,
    DrugRecommendationMIMIC3,
    DrugRecommendationMIMIC4,
    DrugRecommendationOMOP as DrugRecommendationOMOP,
    drug_recommendation_mimic3_fn,
    drug_recommendation_mimic4_fn,
    drug_recommendation_omop_fn,
)
from .ed_disposition_mimic4 import (
    ED_NOTE_DOMAINS as ED_NOTE_DOMAINS,
    ED_OUTCOMES as ED_OUTCOMES,
    EDDispositionMIMIC4 as EDDispositionMIMIC4,
    EDOutcomesMIMIC4 as EDOutcomesMIMIC4,
)
from .ehr_cxr_mimic4 import (
    EHRCXRMortalityMIMIC4 as EHRCXRMortalityMIMIC4,
    EHRCXRPhenotypingMIMIC4 as EHRCXRPhenotypingMIMIC4,
)
from .medpatch_mimic4 import (
    MedPatchMortalityMIMIC4 as MedPatchMortalityMIMIC4,
    MedPatchPhenotypingMIMIC4 as MedPatchPhenotypingMIMIC4,
)
from .prior_exam_preference import (
    PriorExamPreferenceTask as PriorExamPreferenceTask,
)
from .maestro_mortality_mimic4 import (
    MAESTROMortalityMIMIC4 as MAESTROMortalityMIMIC4,
)
from .ehr_foundation_model import (
    EHRFoundationModelTask as EHRFoundationModelTask,
    EventSource as EventSource,
)
from .ehr_text_serialization import (
    CodeDescriber as CodeDescriber,
    EHRTextSerializationTask as EHRTextSerializationTask,
    serialize_ehr as serialize_ehr,
)
from .in_hospital_mortality_meds import (
    InHospitalMortalityMEDS as InHospitalMortalityMEDS,
)
from .in_hospital_mortality_48h_mimic3 import (
    InHospitalMortality48hMIMIC3 as InHospitalMortality48hMIMIC3,
)
from .in_hospital_mortality_mimic4 import InHospitalMortalityMIMIC4
from .kits23_classification import (
    KiTS23MalignancyClassification as KiTS23MalignancyClassification,
    KiTS23MalignancySliceClassification as KiTS23MalignancySliceClassification,
)
from .in_icu_mortality_emdot_mimic4 import (
    InICUMortalityEMDOTMIMIC4 as InICUMortalityEMDOTMIMIC4,
)
from .kits23_segmentation import (
    KiTS23Segmentation as KiTS23Segmentation,
)
from .lab_nowcasting import (
    LabNowcasting as LabNowcasting,
    LabNowcastingMIMIC3 as LabNowcastingMIMIC3,
    LabNowcastingMIMIC4 as LabNowcastingMIMIC4,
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
    LengthOfStayRegressioneICU as LengthOfStayRegressioneICU,
    LengthOfStayRegressionMIMIC3 as LengthOfStayRegressionMIMIC3,
    LengthOfStayRegressionMIMIC4 as LengthOfStayRegressionMIMIC4,
)
from .length_of_stay_stagenet_mimic4 import LengthOfStayStageNetMIMIC4
from .medical_coding import MIMIC3ICD9Coding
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
    ICUAdmissionMEDS as ICUAdmissionMEDS,
    ProlongedLengthOfStayMEDS as ProlongedLengthOfStayMEDS,
)
from .ethos_tasks import (
    EthosOutcomeMEDS as EthosOutcomeMEDS,
    EthosRolloutRule as EthosRolloutRule,
    EthosTimelineMEDS as EthosTimelineMEDS,
)
from .cehrgpt_omop import (
    CEHRGPTTimelineOMOP as CEHRGPTTimelineOMOP,
    decode_cehrgpt_timeline as decode_cehrgpt_timeline,
)
from .fedweight_eicu import FedWeightMortalityEICU as FedWeightMortalityEICU
from .in_hospital_mortality_eicu import InHospitalMortality24hEICU as InHospitalMortality24hEICU
from .in_hospital_mortality_eicu import InHospitalMortality6hEICU as InHospitalMortality6hEICU
from .in_hospital_mortality_eicu import InHospitalMortality12hEICU as InHospitalMortality12hEICU
from .in_hospital_mortality_eicu import InHospitalMortality48hEICU as InHospitalMortality48hEICU
from .in_hospital_mortality_eicu import InHospitalMortality72hEICU as InHospitalMortality72hEICU
from .fedweight_mimic3 import FedWeightMortalityMIMIC3 as FedWeightMortalityMIMIC3
from .evicare_diagnosis import (
    CCSMapping as CCSMapping,
    EviCareDiagnosisPredictionMIMIC3 as EviCareDiagnosisPredictionMIMIC3,
    EviCareDiagnosisPredictionMIMIC4 as EviCareDiagnosisPredictionMIMIC4,
)
from .msd_segmentation import MSDSegmentationTask as MSDSegmentationTask
from .next_visit_diagnosis_prediction import (
    NextVisitDiagnosisPredictionMIMIC3 as NextVisitDiagnosisPredictionMIMIC3,
    NextVisitDiagnosisPredictionMIMIC4 as NextVisitDiagnosisPredictionMIMIC4,
    NextVisitHeartFailurePredictionMIMIC3 as NextVisitHeartFailurePredictionMIMIC3,
    NextVisitHeartFailurePredictionMIMIC4 as NextVisitHeartFailurePredictionMIMIC4,
)
from .medical_transcriptions_classification import MedicalTranscriptionsClassification
from .medical_transcriptions_classification import MedicalTranscriptionsSpecialty as MedicalTranscriptionsSpecialty
from .clinical_jargon_expansion import (
    ClinicalJargonExpansion as ClinicalJargonExpansion,
)
from .mednli_classification import MedNLIClassification as MedNLIClassification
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
from .survival_eicu import InHospitalSurvivalEICU as InHospitalSurvivalEICU
from .survival_mimic3 import InHospitalSurvivalMIMIC3 as InHospitalSurvivalMIMIC3
from .survival_mimic4 import InHospitalSurvivalMIMIC4 as InHospitalSurvivalMIMIC4
from .survival_first_day_mimic4 import (
    FirstDayICUSurvivalMIMIC4 as FirstDayICUSurvivalMIMIC4,
)
from .acuity_eicu import ICUAcuityEICU as ICUAcuityEICU
from .acuity_mimic4 import ICUAcuityMIMIC4 as ICUAcuityMIMIC4
from .ptbxl_age_regression import PTBXLAgeRegression as PTBXLAgeRegression
from .survival_preprocess_support2 import SurvivalPreprocessSupport2
from .survival_time_to_event import (
    SurvivalTimeToEventGBSG as SurvivalTimeToEventGBSG,
)
from .survival_time_to_event import (
    SurvivalTimeToEventSupport2 as SurvivalTimeToEventSupport2,
)
from .discrete_time_survival_support2 import (
    DiscreteTimeSurvivalSupport2 as DiscreteTimeSurvivalSupport2,
)
from .discrete_time_survival_support2 import (
    fit_time_bin_edges as fit_time_bin_edges,
)
from .multi_event_survival_rotterdam import (
    MultiEventSurvivalRotterdam as MultiEventSurvivalRotterdam,
)
from .mortality_prediction_stagenet_mimic4 import (
    MortalityPredictionStageNetMIMIC4,
)
from .dearllm_mortality import (
    DearLLMMortalityPredictionMIMIC3 as DearLLMMortalityPredictionMIMIC3,
    DearLLMMortalityPredictionMIMIC4 as DearLLMMortalityPredictionMIMIC4,
)
from .generate_ehr import (
    EHRCodeSetGenerationMIMIC3 as EHRCodeSetGenerationMIMIC3,
    EHRCodeSetGenerationMIMIC4 as EHRCodeSetGenerationMIMIC4,
    EHRGenerationMIMIC3,
    EHRGenerationMIMIC4,
    EHRSequenceGenerationMIMIC3 as EHRSequenceGenerationMIMIC3,
    EHRSequenceGenerationMIMIC4 as EHRSequenceGenerationMIMIC4,
    decode_dataset,
    to_evaluation_dataframe,
)
from .pad_ufes_20_classification import (
    PADUFES20Classification as PADUFES20Classification,
)
from .pmdata_stress_detection import PMDataStressDetection as PMDataStressDetection
from .patient_linkage import patient_linkage_mimic3_fn
from .jichi_davis_grading import JichiDavisGrading as JichiDavisGrading
from .rsna_pneumonia_classification import (
    RSNAPneumoniaClassification as RSNAPneumoniaClassification,
)
from .bcss_tile_classification import (
    BCSSTileClassification as BCSSTileClassification,
)
from .bcss_tissue_segmentation import (
    BCSSTissueSegmentation as BCSSTissueSegmentation,
)
from .isic2020_embeddings import ISIC2020Embeddings as ISIC2020Embeddings
from .isic2020_melanoma_classification import (
    ISIC2020MelanomaClassification as ISIC2020MelanomaClassification,
)
from .cbis_ddsm_abnormality_classification import (
    CBISDDSMAbnormalityClassification as CBISDDSMAbnormalityClassification,
)
from .cbis_ddsm_classification import (
    CBISDDSMBIRADSClassification as CBISDDSMBIRADSClassification,
    CBISDDSMPathologyClassification as CBISDDSMPathologyClassification,
)
from .cbis_ddsm_density_classification import (
    CBISDDSMDensityClassification as CBISDDSMDensityClassification,
)
from .readmission_prediction import (
    ReadmissionPredictionEICU,
    ReadmissionPredictionMIMIC3,
    ReadmissionPredictionMIMIC4,
    ReadmissionPredictionOMOP,
)
from .cmmd_classification import (
    CMMDMalignancyClassification as CMMDMalignancyClassification,
)
from .cmmd_subtype_classification import (
    CMMDSubtypeClassification as CMMDSubtypeClassification,
)
from .sleep_staging import (
    sleep_staging_isruc_fn,
    sleep_staging_shhs_fn,
    sleep_staging_sleepedf_fn,
)
from .abide_classification import (
    ABIDEAutismClassification as ABIDEAutismClassification,
)
from .sleep_staging_v2 import SleepStagingSequenceSleepEDF as SleepStagingSequenceSleepEDF
from .sleepedf_age_regression import SleepEDFAgeRegression as SleepEDFAgeRegression
from .covid_blues_classification import (
    COVIDBLUESFrameClassification as COVIDBLUESFrameClassification,
)
from .covid_blues_severity import (
    COVIDBLUESSeverityClassification as COVIDBLUESSeverityClassification,
)
from .sleep_staging_v2 import SleepStagingSleepEDF
from .sleep_staging_nsrr import SleepStagingCardioRespiratory  # noqa: F401
from .multi_signal_sleep_staging import (
    MultiSignalSleepStaging as MultiSignalSleepStaging,
)
from .sleep_staging_isruc import SleepStagingISRUC as SleepStagingISRUC
from .sleep_staging_isruc import (
    SleepStagingSequenceISRUC as SleepStagingSequenceISRUC,
)
from .shhs_multimodal_sleep_staging import (
    SHHSMultimodalSleepStaging as SHHSMultimodalSleepStaging,
)
from .sleep_staging_hmc import SleepStagingHMC as SleepStagingHMC
from .temple_university_EEG_tasks import (
    EEGEventsTUEV,
    EEGAbnormalTUAB
)
from .tuh_referential_tasks import (
    EEGAbnormalTUABReferential as EEGAbnormalTUABReferential,
    EEGEventsTUEVReferential as EEGEventsTUEVReferential,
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
from .hbn_psychopathology import (
    HBNPsychopathologyRegression as HBNPsychopathologyRegression,
)
from .hbn_response_time import (
    HBNResponseTimeRegression as HBNResponseTimeRegression,
)
from .sleep_apnea_detection import SleepApneaDetection as SleepApneaDetection
from .soz_localization_hup import (
    SOZLocalizationHUP as SOZLocalizationHUP,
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
from .bciiv2a_left_right_imagery import (
    BCIIV2aLeftRightImagery as BCIIV2aLeftRightImagery,
)
from .bciiv2a_motor_imagery import (
    BCIIV2aMotorImageryClassification as BCIIV2aMotorImageryClassification,
)
from .iiic_seizure_classification import (
    EEGSeizureIIIC as EEGSeizureIIIC,
    IIICSeizureClassification as IIICSeizureClassification,
)
from .wesad import WESADStressClassification as WESADStressClassification
from .phenotype_imputation import PhenotypeImputation as PhenotypeImputation
from .risk_progression_prediction import (
    RiskProgressionPrediction as RiskProgressionPrediction,
)
from .variant_classification import (
    MutationPathogenicityPrediction,
    VariantClassificationClinVar,
)
from .patient_linkage_mimic3 import PatientLinkageMIMIC3Task
from .novelty import (
    COVID19CXRClassificationNovelCOVID as COVID19CXRClassificationNovelCOVID,
    COVID19CXRClassificationNovelLungOpacity as COVID19CXRClassificationNovelLungOpacity,
    COVID19CXRClassificationNovelNormal as COVID19CXRClassificationNovelNormal,
    COVID19CXRClassificationNovelViralPneumonia as COVID19CXRClassificationNovelViralPneumonia,
    ISIC2019ClassificationNovelMEL as ISIC2019ClassificationNovelMEL,
    ISIC2019ClassificationNovelNV as ISIC2019ClassificationNovelNV,
    ISIC2019ClassificationNovelBCC as ISIC2019ClassificationNovelBCC,
    ISIC2019ClassificationNovelAK as ISIC2019ClassificationNovelAK,
    ISIC2019ClassificationNovelBKL as ISIC2019ClassificationNovelBKL,
    ISIC2019ClassificationNovelDF as ISIC2019ClassificationNovelDF,
    ISIC2019ClassificationNovelVASC as ISIC2019ClassificationNovelVASC,
    ISIC2019ClassificationNovelSCC as ISIC2019ClassificationNovelSCC,
    EEGEventsTUEVNovelSPSW as EEGEventsTUEVNovelSPSW,
    EEGEventsTUEVNovelGPED as EEGEventsTUEVNovelGPED,
    EEGEventsTUEVNovelPLED as EEGEventsTUEVNovelPLED,
    EEGEventsTUEVNovelEYEM as EEGEventsTUEVNovelEYEM,
    EEGEventsTUEVNovelARTF as EEGEventsTUEVNovelARTF,
    EEGEventsTUEVNovelBCKG as EEGEventsTUEVNovelBCKG,
)
from .spes_soz_localization import (
    SPESSOZLocalization as SPESSOZLocalization,
)
from .knowrare_eicu import (
    KnowRareICUMortalityEICU as KnowRareICUMortalityEICU,
)
from .knowrare_mimic3 import (
    KnowRareICUMortalityMIMIC3 as KnowRareICUMortalityMIMIC3,
)
from .knowrare_mimic4 import (
    KnowRareICUMortalityMIMIC4 as KnowRareICUMortalityMIMIC4,
)
from .keep import KeepConditionHistoryTask as KeepConditionHistoryTask
from .keep import KeepCooccurrenceResult as KeepCooccurrenceResult
from .keep import build_keep_cooccurrence as build_keep_cooccurrence
from .keep import build_keep_omop_ancestor_rollup as build_keep_omop_ancestor_rollup
from .value_set_completion import (
    ValueSetCompletion as ValueSetCompletion,
    build_retrieval_index as build_retrieval_index,
)
from .value_set_completion_extended import (
    ValueSetCompletionExtended as ValueSetCompletionExtended,
)
from .value_set_pair_classification import (
    ValueSetPairClassification as ValueSetPairClassification,
    build_hybrid_retrieval_index as build_hybrid_retrieval_index,
)
from .yaib_mimic3 import (
    YAIBAKIMIMIC3 as YAIBAKIMIMIC3,
    YAIBKidneyFunctionMIMIC3 as YAIBKidneyFunctionMIMIC3,
    YAIBLengthOfStayMIMIC3 as YAIBLengthOfStayMIMIC3,
    YAIBMortalityMIMIC3 as YAIBMortalityMIMIC3,
    YAIBSepsisMIMIC3 as YAIBSepsisMIMIC3,
)
from .yaib_mimic4 import (
    YAIBAKIMIMIC4 as YAIBAKIMIMIC4,
    YAIBKidneyFunctionMIMIC4 as YAIBKidneyFunctionMIMIC4,
    YAIBLengthOfStayMIMIC4 as YAIBLengthOfStayMIMIC4,
    YAIBMortalityMIMIC4 as YAIBMortalityMIMIC4,
    YAIBSepsisMIMIC4 as YAIBSepsisMIMIC4,
)
from .yaib_eicu import (
    YAIBAKIEICU as YAIBAKIEICU,
    YAIBKidneyFunctionEICU as YAIBKidneyFunctionEICU,
    YAIBLengthOfStayEICU as YAIBLengthOfStayEICU,
    YAIBMortalityEICU as YAIBMortalityEICU,
    YAIBSepsisEICU as YAIBSepsisEICU,
)

from .tpc_eicu import TPCLengthOfStayEICU as TPCLengthOfStayEICU
from .tpc_day_one import TPCDayOne as TPCDayOne
from .cross_site_chestxray import CrossSiteChestXrayBinary as CrossSiteChestXrayBinary

from .tcga_survival_prediction import TCGASurvivalPrediction as TCGASurvivalPrediction
from .query_focused_ehr import QueryFocusedEHRTask as QueryFocusedEHRTask

from .diagnosis_evidence_retrieval import (
    DiagnosisEvidenceRetrievalMIMIC3 as DiagnosisEvidenceRetrievalMIMIC3,
)
from .vasopressor_onset_mimic3 import VasopressorOnsetMIMIC3 as VasopressorOnsetMIMIC3
from .vasopressor_onset_mimic4 import VasopressorOnsetMIMIC4 as VasopressorOnsetMIMIC4
from .short_term_survival import (
    ShortTermSurvivalMIMIC3 as ShortTermSurvivalMIMIC3,
)
from .planted_signal import (
    PLANTED_SIGNAL_COMPLEXITIES as PLANTED_SIGNAL_COMPLEXITIES,
    PlantedSignalTask as PlantedSignalTask,
    create_planted_signal_dataset as create_planted_signal_dataset,
    generate_planted_signal_ehr as generate_planted_signal_ehr,
)
from .regensburg_pediatric_appendicitis import (
    ALL_TABULAR_FEATURES as ALL_TABULAR_FEATURES,
    APPENDICITIS_FEATURE_SETS as APPENDICITIS_FEATURE_SETS,
    APPENDICITIS_TARGETS as APPENDICITIS_TARGETS,
    CLINICAL_LAB_FEATURES as CLINICAL_LAB_FEATURES,
    EXCLUDED_LEAKAGE_COLUMNS as EXCLUDED_LEAKAGE_COLUMNS,
    SCORE_INPUT_FEATURES as SCORE_INPUT_FEATURES,
    STRUCTURED_US_FEATURES as STRUCTURED_US_FEATURES,
    MultiViewUltrasoundProcessor as MultiViewUltrasoundProcessor,
    PediatricAppendicitisTask as PediatricAppendicitisTask,
)
from .pecarn_head_trauma import (
    HEAD_TRAUMA_AGE_STRATA as HEAD_TRAUMA_AGE_STRATA,
    HEAD_TRAUMA_FEATURE_SETS as HEAD_TRAUMA_FEATURE_SETS,
    HEAD_TRAUMA_TARGETS as HEAD_TRAUMA_TARGETS,
    PECARN_ALL_CLINICAL_FEATURES as PECARN_ALL_CLINICAL_FEATURES,
    PECARN_EXCLUDED_LEAKAGE_COLUMNS as PECARN_EXCLUDED_LEAKAGE_COLUMNS,
    PECARN_RULE_INPUT_FEATURES as PECARN_RULE_INPUT_FEATURES,
    PECARNHeadTraumaTask as PECARNHeadTraumaTask,
)

from .rare_disease_prediction import (
    RareDiseaseDiagnosisEICU as RareDiseaseDiagnosisEICU,
    RareDiseaseDiagnosisMIMIC3 as RareDiseaseDiagnosisMIMIC3,
    RareDiseaseDiagnosisMIMIC4 as RareDiseaseDiagnosisMIMIC4,
    RareDiseaseDrugRecommendationEICU as RareDiseaseDrugRecommendationEICU,
    RareDiseaseDrugRecommendationMIMIC3 as RareDiseaseDrugRecommendationMIMIC3,
    RareDiseaseDrugRecommendationMIMIC4 as RareDiseaseDrugRecommendationMIMIC4,
    compute_rare_disease_metrics as compute_rare_disease_metrics,
    split_common_rare_codes as split_common_rare_codes,
)

# Imported last: this task imports pyhealth.datasets, which imports the tasks
# above, so they must already be defined.
from .medmod_mortality_mimic4 import (
    MedModInHospitalMortality as MedModInHospitalMortality,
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

from .temporal_outcome_prediction_mimic4 import (
    TemporalClinicalOutcomePredictionMIMIC4 as TemporalClinicalOutcomePredictionMIMIC4,
)
from .diffmv_eicu import DiffmvLengthOfStayEICU as DiffmvLengthOfStayEICU
from .icu_readmission import ICUReadmissionMIMIC3 as ICUReadmissionMIMIC3
from .mmash_sleep_efficiency import MMASHSleepEfficiency as MMASHSleepEfficiency
