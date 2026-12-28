Tasks
========
We support various real-world healthcare predictive tasks defined by **function calls**. The following example tasks are collected from top AI/Medical venues, such as:

(i) Drug Recommendation [Yang et al. IJCAI 2021a, Yang et al. IJCAI 2021b, Shang et al. AAAI 2020]

(ii) Readmission Prediction [Choi et al. AAAI 2021]

(iii) Mortality Prediction [Choi et al. AAAI 2021]

(iv) Length of Stay Prediction

(v) Sleep Staging [Yang et al. ArXix 2021]

Getting Started
---------------

New to PyHealth tasks? Start here:

- **Browse tasks**: `pyhealth.dev/tasks <https://pyhealth.dev/tasks.html>`_ lists every task with the dataset it runs on. Each task page below also links to its dataset, and each dataset page lists its tasks
- **Tutorial**: `Introduction to pyhealth.tasks <https://colab.research.google.com/drive/1QB0acnGb-wOuK53UNSgHxjCW74QeYjUl?usp=sharing>`_ - Learn the basics of defining and using tasks
- **Code Examples**: Browse all examples online at https://github.com/sunlabuiuc/PyHealth/tree/master/examples
- **Pipeline Examples**: Check out our :doc:`../tutorials` page for complete end-to-end examples including:

  - Mortality Prediction Pipeline
  - Readmission Prediction Pipeline
  - Medical Coding Pipeline
  - Chest X-ray Classification Pipeline

These tutorials demonstrate how to load datasets, apply tasks, train models, and evaluate results.

Understanding Tasks and Processors
-----------------------------------

Tasks define **what** data to extract (via ``input_schema`` and ``output_schema``), while **processors** define **how** to transform that data into tensors for model training.

After you define a task:

1. **Task execution**: The task function extracts relevant features from patient records and generates samples
2. **Processor application**: Processors automatically transform these samples into model-ready tensors based on the schemas

**Example workflow:**

.. code-block:: python

    # 1. Define a task with input/output schemas
    task = MortalityPredictionMIMIC4()
    # input_schema = {"conditions": "sequence", "procedures": "sequence"}
    # output_schema = {"mortality": "binary"}

    # 2. Apply task to dataset
    sample_dataset = base_dataset.set_task(task)

    # 3. Processors automatically transform samples:
    #    - "sequence" -> SequenceProcessor (converts codes to indices)
    #    - "binary" -> BinaryLabelProcessor (converts labels to tensors)

    # 4. Get model-ready tensors
    sample = sample_dataset[0]
    # sample["conditions"] is now a tensor of token indices
    # sample["mortality"] is now a binary tensor [0] or [1]

**Learn more about processors:**

- See the :doc:`processors` documentation for details on all available processors
- Learn about string keys (``"sequence"``, ``"binary"``, etc.) that map to specific processors
- Discover how to customize processor behavior with kwargs tuples
- Understand processor types for different data modalities (text, images, signals, etc.)

Writing a Custom Task
----------------------

When a built-in task doesn't match your cohort or prediction target, you can
define your own by subclassing :class:`~pyhealth.tasks.BaseTask`. The class
needs three things: a name, input and output schemas, and a ``__call__``
method that processes one patient at a time.

.. code-block:: python

    from pyhealth.tasks import BaseTask
    from pyhealth.data import Patient
    from typing import List, Dict, Any

    class MyMortalityTask(BaseTask):
        task_name: str = "MyMortalityTask"

        input_schema: Dict[str, str] = {
            "conditions": "sequence",   # maps to SequenceProcessor
            "procedures": "sequence",
        }
        output_schema: Dict[str, str] = {
            "label": "binary"           # maps to BinaryLabelProcessor
        }

        def __call__(self, patient: Patient) -> List[Dict[str, Any]]:
            samples = []
            for adm in patient.get_events("admissions"):
                label = 1 if adm.hospital_expire_flag == "1" else 0

                # Fetch historical diagnoses up to this admission
                conditions = patient.get_events("diagnoses_icd", end=adm.timestamp)
                cond_codes = [e.icd_code for e in conditions]

                if not cond_codes:
                    continue

                samples.append({
                    "conditions": [cond_codes],  # wrapped in a list for the sequence processor
                    "procedures": [[]],
                    "label": label,
                })
            return samples

The ``__call__`` method receives one ``Patient`` and returns a list of sample
dictionaries. Each dictionary's keys should match the schemas you declared.
Returning an empty list is fine — PyHealth simply skips that patient. Note
that event attribute names are always lowercase (e.g. ``e.icd_code`` rather
than ``e.ICD_CODE``) because PyHealth lowercases all column names at ingest
time. Timestamps are accessed through ``event.timestamp`` rather than the
original column name like ``charttime``, since PyHealth normalises them into
a single property.

Task Views
----------

Tasks define the cohort, prediction time, label and the raw input fields. A
task does **not** define model-specific tensor layouts. Instead, record-based
tasks emit lossless :class:`~pyhealth.data.records.Record` values from
``pyhealth.data.records`` (such as ``Numeric``, ``Code``, ``CodeSet``,
``SeriesNode``, ``StructNode`` and ``EventSeries``) and declare the emitted
field names in ``input_fields``. ``BaseTask`` is decoupled from both views and
models: tasks are not constructed with a view or model argument and do not
carry view tables or per-task view settings; the view is chosen externally.

A :class:`~pyhealth.views.TaskView` projects those same task samples into the
input layout a model family reads. The view is chosen when the task is applied
to a dataset, through ``dataset.set_task(task, view=..., split=...)`` or
``create_sample_dataset(..., view=...)``:

.. code-block:: python

    from pyhealth.datasets import PatientSplit, SubjectSplit
    from pyhealth.models import RNN_V2, Transformer
    from pyhealth.tasks import YAIBMortalityMIMIC4
    from pyhealth.views import JaggedView, TaskView

    task = YAIBMortalityMIMIC4()
    split = SubjectSplit.load_or_draw(
        dataset, "seed0", PatientSplit((0.8, 0.1, 0.1))
    )
    train, val, test = dataset.set_task(task, view=JaggedView(), split=split)

    # Pick the view a model class accepts, or pass a registered view name.
    dense_train, dense_val, dense_test = dataset.set_task(
        task, view=TaskView.for_model(Transformer), split=split
    )
    # TaskView.for_model(Transformer) is DenseView(); view="dense" is equivalent.

Every view of a task uses the same samples, labels, split and task cache:
``__call__`` runs once and is cached once, and ``SubjectSplit.load_or_draw``
saves one patient-to-part assignment for every task on the dataset. Everything
else may differ per view: imputation, scaling, encoding and layout. View state
that learns from data is fitted on the training split only, so such views
require ``split=`` (``dataset.set_task`` raises without it). Calling
``create_sample_dataset(..., view=...)`` directly with a fitted view and
``split=None`` emits a warning because validation/test samples shaped the view.

The built-in views live in :mod:`pyhealth.views` (see :doc:`views`):

.. list-table::
   :header-rows: 1
   :widths: 16 42 42

   * - View
     - Output
     - Read by
   * - :class:`~pyhealth.views.DenseView` (``"dense"``)
     - Padded ``(value, mask)`` series tensors and dense static vectors (with
       missing indicators and training-split standardization)
     - RNN, MultimodalRNN, Transformer, TCN, RETAIN, MultimodalRETAIN,
       AdaCare, MultimodalAdaCare, ConCare, StageNet, StageAttentionNet,
       GRASP, Agent, JambaEHR, KnowRare, BEHRT, BiteNet, UDC, CNN, GCN, GAT,
       Deepr, EHRMamba, MAESTRO, MLP, LogisticRegression
   * - :class:`~pyhealth.views.JaggedView` (``"jagged"``)
     - Packed hierarchical records via ``JaggedFeatureProcessor``, without
       padding; static records are a ``single`` level
     - RNN_V2, SequenceTransformerNetwork
   * - :class:`~pyhealth.views.TabularView` (``"tabular"``)
     - One fixed-width vector per sample: configurable series summaries
       (last, mean, min, max, fraction measured) plus static features and
       optional code bags
     - XGBoostModel, LightGBMModel, CaliForest, LogisticRegression, MLP,
       SequenceTransformerNetwork
   * - :class:`~pyhealth.views.EventView` (``"events"``)
     - Chronological ``(time, code, value, unit)`` ``events`` and
       ``birth_datetime``; by default static non-age values and codes are
       emitted as origin events (``include_static_events=True``), and
       ``code_prefix`` / ``code_overrides`` rename or map event codes
     - HFEHRFoundationModel, CLMBR
   * - :class:`~pyhealth.views.LLMTextView` (``"llm_text"``)
     - A single serialized clinical ``prompt`` string for LLM encoders
     - LLM / text-encoder pipelines

A model lists the views it accepts in ``accepted_views``, most preferred
first. ``TaskView.for_model(ModelClass)`` returns the first matching registered
view; building a model on a dataset built with a view it does not read raises
an error naming the view to use. A model that reads a view takes each field's
parts by the names in its processor's ``schema()``
(``pyhealth.models.utils.unpack_feature``), not by position. ``DenseView``
gives ``(value, mask)`` (StageNet processors give ``(time, value)``), and the
dense models leave padded steps out by that mask, so a sample's prediction does
not depend on batch padding. Three are batch-dependent by design: GRASP
clusters the patients of a batch, Agent samples actions even in evaluation,
and MAESTRO's sparse attention samples keys over the padded length.

**Unsupported fields, dropped modalities and the manifest.** Every view
defaults to ``on_unsupported="error"``: an unsupported field or record modality
raises instead of being silently ignored. Pass ``on_unsupported="drop"`` to
drop and record such fields, and/or ``drop_modalities=(Image, Volume)`` to
recursively prune matching record types from nested series, sets, structs and
graphs. Each built dataset exposes the fitted view through
``dataset.view_obj``, the view name through ``dataset.view`` (``None`` for
legacy tasks without a view), and the audit manifest through
``dataset.view_manifest`` (a :class:`~pyhealth.views.ViewManifest` with
``view_name``, ``consumed_fields``, ``dropped_fields`` and ``warnings``). For
example:

.. code-block:: python

    from pyhealth.data.records import Image
    from pyhealth.views import TabularView

    view = TabularView(on_unsupported="drop", drop_modalities=(Image,))
    samples = create_sample_dataset(
        records, {}, task.output_schema, view=view, input_fields=task.input_fields
    )
    print(samples.view_manifest.dropped_fields)

**EventView details.** ``EventView`` merges timed record fields into one
chronological event stream and derives ``birth_datetime`` from the static age
field (``age_key="age"``). Static non-age numerics and codes become origin
events by default (``include_static_events=True``); set
``include_static_events=False`` to send them through ``on_unsupported``.
Codes default to bare column/feature names; ``code_prefix="YAIB"`` emits
``YAIB/<feature>`` and ``code_overrides={...}`` maps specific codes (for
example to a pretrained vocabulary's LOINC code). ``model.coverage_report()``
shows how many events a foundation model recognized.

**Writing a record-based task.** Declare ``input_fields`` and emit lossless
records; then any view above can project the same task output:

.. code-block:: python

    from pyhealth.tasks import BaseTask
    from pyhealth.views import DenseView

    class MyICUTask(BaseTask):
        task_name = "MyICUTask"
        input_fields = ("dynamic", "static")
        output_schema = {"mortality": "binary"}

        def __call__(self, patient):
            ...  # return lossless Record values in "dynamic" and "static"

    train, val, test = dataset.set_task(
        MyICUTask(), view=DenseView(), split=PatientSplit((0.8, 0.1, 0.1))
    )

Legacy tasks can continue to declare an ``input_schema`` of processor specs
and work without a view. Record-based tasks have ``input_schema == {}`` and
require a view at ``set_task`` / ``create_sample_dataset`` time. For custom
projection behavior, subclass :class:`~pyhealth.views.TaskView` and register
it with ``register_view`` instead of adding view logic to a task.

Processor String Keys
----------------------

The string values in your schemas map to specific processor classes. Here is
a quick reference:

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - String key
     - Processor
     - Typical use
   * - ``"sequence"``
     - ``SequenceProcessor``
     - Diagnosis codes, procedure codes, drug names
   * - ``"nested_sequence"``
     - ``NestedSequenceProcessor``
     - Cumulative visit history (drug recommendation, readmission)
   * - ``"nested_multihot"``
     - ``NestedMultiHotProcessor``
     - Per-visit code sets (HALO; see ``EHRGenerationMIMIC3``)
   * - ``"tensor"``
     - ``TensorProcessor``
     - Aggregated numeric values (e.g. last lab value per item)
   * - ``"timeseries"``
     - ``TimeseriesProcessor``
     - Irregular time-series measurements
   * - ``"multi_hot"``
     - ``MultiHotProcessor``
     - Demographics, comorbidity flags
   * - ``"text"``
     - ``TextProcessor``
     - Clinical notes
   * - ``"binary"``
     - ``BinaryLabelProcessor``
     - Binary classification label (0 / 1)
   * - ``"multiclass"``
     - ``MultiClassLabelProcessor``
     - Multi-class label
   * - ``"multilabel"``
     - ``MultiLabelProcessor``
     - Multi-label classification
   * - ``"regression"``
     - ``RegressionLabelProcessor``
     - Continuous regression target

How set_task() Works
---------------------

Calling ``dataset.set_task(task)`` iterates over every patient in the
dataset, runs your ``__call__`` method on each one, fits all the processors
on the collected samples, then serialises everything to disk as LitData
``.ld`` files. The result is a :class:`~pyhealth.datasets.SampleDataset` that
supports ``len()`` and index access, ready for a DataLoader.

.. code-block:: python

    sample_ds = dataset.set_task(MyMortalityTask(), num_workers=4)
    len(sample_ds)   # total ML samples across all patients
    sample_ds[0]     # a single sample dict with tensor values

If you re-run ``set_task()`` with the same task and processor configuration,
PyHealth detects the existing cache and skips reprocessing. The cache key holds
the task's arguments and schemas but not its code, so after you edit a task's
``__call__``, run ``dataset.clear_task_cache(task)`` (see *Task caches and when
to clear them* in :doc:`datasets`). During
development it is useful to set ``dev=True`` on the dataset, which limits
processing to 1 000 patients so iterations are fast.

.. note::

   **A note on multiprocessing.** ``set_task()`` can spawn worker processes
   when ``num_workers > 1``. On macOS and Linux this requires the standard
   Python multiprocessing guard around your top-level script:

   .. code-block:: python

       if __name__ == '__main__':
           sample_ds = dataset.set_task(task, num_workers=4)

   Without this guard, Python may try to re-import and re-run the script in
   each worker process, leading to infinite recursion. This is a general
   Python multiprocessing requirement, not specific to PyHealth.

Available Tasks
---------------

.. toctree::
    :maxdepth: 3

    Base Task <tasks/pyhealth.tasks.BaseTask>
    Task Card <tasks/pyhealth.tasks.TaskCard>
    CDC COVID-19 Mortality <tasks/pyhealth.tasks.CDCCOVIDMortalityPrediction>
    PBC Competing Risks <tasks/pyhealth.tasks.competing_risks_pbc>
    SEER Survival Prediction <tasks/pyhealth.tasks.SEERSurvivalPrediction>
    SEER Temporal Survival Prediction <tasks/pyhealth.tasks.SEERTemporalSurvivalPrediction>
    Competing-Risk Preprocessing <tasks/pyhealth.tasks.competing_risks>
    In-Hospital Mortality (MIMIC-IV) <tasks/pyhealth.tasks.InHospitalMortalityMIMIC4>
    In-Hospital Mortality (MEDS) <tasks/pyhealth.tasks.InHospitalMortalityMEDS>
    In-ICU Mortality over Time (EMDOT, MIMIC-IV) <tasks/pyhealth.tasks.InICUMortalityEMDOTMIMIC4>
    In-Hospital Mortality 48h (MIMIC-III) <tasks/pyhealth.tasks.InHospitalMortality48hMIMIC3>
    Short-Term Survival (MIMIC-III) <tasks/pyhealth.tasks.short_term_survival>
    DearLLM Mortality (MIMIC-III/IV) <tasks/pyhealth.tasks.dearllm_mortality>
    ICU Admission (MEDS) <tasks/pyhealth.tasks.ICUAdmissionMEDS>
    Hospital Readmission (MEDS) <tasks/pyhealth.tasks.HospitalReadmissionMEDS>
    Prolonged Length of Stay (MEDS) <tasks/pyhealth.tasks.ProlongedLengthOfStayMEDS>
    EviCare Diagnosis Prediction (MIMIC-III/IV) <tasks/pyhealth.tasks.evicare_diagnosis>
    ETHOS Timelines (MEDS) <tasks/pyhealth.tasks.EthosTimelineMEDS>
    ETHOS Zero-Shot Outcomes (MEDS) <tasks/pyhealth.tasks.EthosOutcomeMEDS>
    CEHR-GPT Timelines (OMOP) <tasks/pyhealth.tasks.CEHRGPTTimelineOMOP>
    FedWeight ICU Mortality (eICU) <tasks/pyhealth.tasks.FedWeightMortalityEICU>
    FedWeight ICU Mortality (MIMIC-III) <tasks/pyhealth.tasks.FedWeightMortalityMIMIC3>
    Delphi Trajectory (MEDS) <tasks/pyhealth.tasks.DelphiTrajectoryMEDS>
    Delphi Trajectory (MIMIC-IV) <tasks/pyhealth.tasks.DelphiTrajectoryMIMIC4>
    Delphi Trajectory (UK Biobank) <tasks/pyhealth.tasks.DelphiTrajectoryUKB>
    MIMIC-III ICD-9 Coding <tasks/pyhealth.tasks.MIMIC3ICD9Coding>
    MIMIC-III ICD-9 Category Classification <tasks/pyhealth.tasks.MIMIC3ICD9CategoryClassification>
    Patient Summarization (MIMIC-IV-Note) <tasks/pyhealth.tasks.PatientSummarizationMIMIC4>
    Unsupported-Fact Filter <tasks/pyhealth.tasks.patient_summarization_filter>
    BMD-HS Disease Classification <tasks/pyhealth.tasks.bmd_hs_disease_classification>
    Cardiology Detection <tasks/pyhealth.tasks.cardiology_detect>
    CPSC 2018 HeartLang Classification <tasks/pyhealth.tasks.CPSC2018HeartLangClassification>
    Clinical Presence Mortality (MIMIC-III) <tasks/pyhealth.tasks.ClinicalPresenceMortalityMIMIC3>
    COVID-19 CXR Classification <tasks/pyhealth.tasks.COVID19CXRClassification>
    COVID-19 CXR Image Generation <tasks/pyhealth.tasks.COVID19CXRImageGeneration>
    PTB-XL Multilabel Classification <tasks/pyhealth.tasks.PTBXLMultilabelClassification>
    PTB-XL Label-Group Classification <tasks/pyhealth.tasks.PTBXLLabelGroupClassification>
    PTB-XL Reduced-Lead Rhythm Classification <tasks/pyhealth.tasks.PTBXLReducedLeadRhythm>
    PTB-XL HeartLang Classification <tasks/pyhealth.tasks.PTBXLHeartLangClassification>
    PTB-XL Heartbeat MI <tasks/pyhealth.tasks.PTBXLHeartbeatMI>
    PTB-XL Forecasting <tasks/pyhealth.tasks.PTBXLForecasting>
    Chapman-Shaoxing ECG Classification <tasks/pyhealth.tasks.ChapmanShaoxingSuperclassClassification>
    Chapman-Shaoxing HeartLang Classification <tasks/pyhealth.tasks.ChapmanShaoxingHeartLangClassification>
    CLIMB ECG Classification <tasks/pyhealth.tasks.CLIMBECGClassification>
    PhysioNet 2012 Forecasting <tasks/pyhealth.tasks.PhysioNet2012Forecasting>
    PhysioNet 2012 In-Hospital Mortality <tasks/pyhealth.tasks.PhysioNet2012InHospitalMortality>
    PhysioNet 2012 Mortality <tasks/pyhealth.tasks.PhysioNet2012Mortality>
    PhysioNet 2012 Step-Wise Mortality <tasks/pyhealth.tasks.physionet2012_stepwise_mortality>
    PhysioNet 2019 Sepsis <tasks/pyhealth.tasks.PhysioNet2019Sepsis>
    Disease Progression (MIMIC-IV + Chest ImaGenome) <tasks/pyhealth.tasks.DiseaseProgressionMIMIC4>
    DKA Prediction (MIMIC-IV) <tasks/pyhealth.tasks.dka>
    Drug Recommendation <tasks/pyhealth.tasks.drug_recommendation>
    EHR + CXR In-Hospital Mortality (MIMIC-IV) <tasks/pyhealth.tasks.EHRCXRMortalityMIMIC4>
    EHR + CXR Phenotyping (MIMIC-IV) <tasks/pyhealth.tasks.EHRCXRPhenotypingMIMIC4>
    EHR + CXR + Notes In-Hospital Mortality (MIMIC-IV, MedPatch) <tasks/pyhealth.tasks.MedPatchMortalityMIMIC4>
    EHR + CXR + Notes Phenotyping (MIMIC-IV, MedPatch) <tasks/pyhealth.tasks.MedPatchPhenotypingMIMIC4>
    Prior-Exam Preference Editing (MIMIC-CXR) <tasks/pyhealth.tasks.PriorExamPreferenceTask>
    EHR + CXR Decompensation (MIMIC-IV, MedMod) <tasks/pyhealth.tasks.MedModDecompensationMIMIC4>
    EHR Generation <tasks/pyhealth.tasks.generate_ehr>
    LabTOP Lab Value Prediction (HiRID) <tasks/pyhealth.tasks.labtop_hirid>
    Length of Stay Prediction <tasks/pyhealth.tasks.length_of_stay_prediction>
    Length of Stay Prediction (StageNet MIMIC-IV) <tasks/pyhealth.tasks.length_of_stay_stagenet_mimic4>
    MedMod In-Hospital Mortality (MIMIC-IV + CXR) <tasks/pyhealth.tasks.MedModInHospitalMortality>
    Medical Transcriptions Classification <tasks/pyhealth.tasks.MedicalTranscriptionsClassification>
    Clinical Jargon Expansion (MedLingo) <tasks/pyhealth.tasks.ClinicalJargonExpansion>
    MPF Clinical Prediction (FHIR) <tasks/pyhealth.tasks.mpf_clinical_prediction>
    Mortality Prediction (Next Visit) <tasks/pyhealth.tasks.mortality_prediction>
    Diagnosis Evidence Retrieval (MIMIC-III) <tasks/pyhealth.tasks.diagnosis_evidence_retrieval>
    Mortality Prediction (StageNet MIMIC-IV) <tasks/pyhealth.tasks.mortality_prediction_stagenet_mimic4>
    Next-Visit Diagnosis Prediction <tasks/pyhealth.tasks.next_visit_diagnosis_prediction>
    Patient Linkage (MIMIC-III, legacy) <tasks/pyhealth.tasks.patient_linkage_mimic3_fn>
    Patient Linkage (MIMIC-III) <tasks/pyhealth.tasks.patient_linkage_mimic3>
    Readmission Prediction <tasks/pyhealth.tasks.readmission_prediction>
    Stress Detection (PMData) <tasks/pyhealth.tasks.PMDataStressDetection>
    Sleep Staging <tasks/pyhealth.tasks.sleep_staging>
    Sleep Staging (SleepEDF) <tasks/pyhealth.tasks.SleepStagingSleepEDF>
    Sleep-EDF Forecasting <tasks/pyhealth.tasks.SleepEDFForecasting>
    Sleep Staging (Cardio-Respiratory, NSRR) <tasks/pyhealth.tasks.SleepStagingCardioRespiratory>
    Sleep Staging Sequences (SleepEDF) <tasks/pyhealth.tasks.SleepStagingSequenceSleepEDF>
    Multi-Signal Sleep Staging (NSRR) <tasks/pyhealth.tasks.MultiSignalSleepStaging>
    Sleep Staging (ISRUC) <tasks/pyhealth.tasks.SleepStagingISRUC>
    Sleep Staging Sequences (ISRUC) <tasks/pyhealth.tasks.SleepStagingSequenceISRUC>
    Sleep Staging (HMC) <tasks/pyhealth.tasks.SleepStagingHMC>
    Psychopathology Regression (HBN-EEG) <tasks/pyhealth.tasks.HBNPsychopathologyRegression>
    Response Time Regression (HBN-EEG) <tasks/pyhealth.tasks.HBNResponseTimeRegression>
    Seizure Onset Zone Localization (HUP iEEG) <tasks/pyhealth.tasks.SOZLocalizationHUP>
    Sleep Staging (DREAMT) <tasks/pyhealth.tasks.SleepStagingDREAMT>
    Temple University EEG Tasks <tasks/pyhealth.tasks.temple_university_EEG_tasks>
    Temple University EEG Tasks (referential channels) <tasks/pyhealth.tasks.tuh_referential_tasks>
    CHB-MIT Seizure Detection <tasks/pyhealth.tasks.SeizureDetectionCHBMIT>
    Helsinki Neonatal Seizure Detection <tasks/pyhealth.tasks.SeizureDetectionHelsinki>
    Ear-EEG Sleep Staging (EESM23) <tasks/pyhealth.tasks.SleepStagingEarEEG>
    NHANES 5-Year Mortality Prediction <tasks/pyhealth.tasks.NHANESMortalityPrediction>
    IIIC Seizure Classification <tasks/pyhealth.tasks.iiic_seizure_classification>
    EEGBCI Tasks <tasks/pyhealth.tasks.eegbci>
    AHEPA Dementia Classification <tasks/pyhealth.tasks.DementiaClassificationAHEPA>
    BCI Competition IV 2a Motor Imagery <tasks/pyhealth.tasks.BCIIV2aMotorImageryClassification>
    BCI Competition IV 2a Left vs Right Hand <tasks/pyhealth.tasks.BCIIV2aLeftRightImagery>
    MIT-BIH ECG Anomaly Detection <tasks/pyhealth.tasks.mitbih>
    PTB-XL Tasks <tasks/pyhealth.tasks.ptbxl>
    WESAD Stress Classification <tasks/pyhealth.tasks.wesad>
    Sleep Staging v2 <tasks/pyhealth.tasks.sleep_staging_v2>
    SHHS Multimodal Sleep Staging <tasks/pyhealth.tasks.shhs_multimodal_sleep_staging>
    Benchmark EHRShot <tasks/pyhealth.tasks.benchmark_ehrshot>
    EHR Text Serialization (LLM encoders) <tasks/pyhealth.tasks.ehr_text_serialization>
    EHR Foundation Model Timelines <tasks/pyhealth.tasks.ehr_foundation_model>
    ED Disposition and Outcomes (MIMIC-IV-ED) <tasks/pyhealth.tasks.ed_disposition_mimic4>
    ChestX-ray14 Binary Classification <tasks/pyhealth.tasks.ChestXray14BinaryClassification>
    ISIC 2019 Skin Lesion Classification <tasks/pyhealth.tasks.ISIC2019Classification>
    De-Identification NER <tasks/pyhealth.tasks.DeIDNERTask>
    ChestX-ray14 Multilabel Classification <tasks/pyhealth.tasks.ChestXray14MultilabelClassification>
    MIMIC-CXR Study Classification <tasks/pyhealth.tasks.MIMICCXRStudyClassification>
    Barttender ChestX-ray14 Classification <tasks/pyhealth.tasks.BarttenderChestXray14Classification>
    HAM10000 Skin Lesion Classification <tasks/pyhealth.tasks.HAM10000Classification>
    HAM10000 Malignancy with Sensitive Attributes <tasks/pyhealth.tasks.HAM10000MalignancyClassification>
    PH2 Artifact Sensitivity Classification <tasks/pyhealth.tasks.PH2ArtifactClassification>
    Polyp Detection <tasks/pyhealth.tasks.PolypDetection>
    MSD Segmentation <tasks/pyhealth.tasks.MSDSegmentationTask>
    CHAOS Segmentation Tasks <tasks/pyhealth.tasks.CHAOSSegmentation>
    RSNA Pneumonia Classification <tasks/pyhealth.tasks.RSNAPneumoniaClassification>
    PAD-UFES-20 Skin Lesion Classification <tasks/pyhealth.tasks.PADUFES20Classification>
    ISIC 2020 Melanoma Classification <tasks/pyhealth.tasks.ISIC2020MelanomaClassification>
    CBIS-DDSM Mammography Classification <tasks/pyhealth.tasks.cbis_ddsm_classification>
    CBIS-DDSM Abnormality Type Classification <tasks/pyhealth.tasks.CBISDDSMAbnormalityClassification>
    CBIS-DDSM Breast Density Classification <tasks/pyhealth.tasks.CBISDDSMDensityClassification>
    Variant Classification (ClinVar) <tasks/pyhealth.tasks.VariantClassificationClinVar>
    Jichi Davis DR Grading <tasks/pyhealth.tasks.JichiDavisGrading>
    Mutation Pathogenicity (COSMIC) <tasks/pyhealth.tasks.MutationPathogenicityPrediction>
    Phenotype Imputation (GWAS) <tasks/pyhealth.tasks.PhenotypeImputation>
    Risk Progression Prediction <tasks/pyhealth.tasks.RiskProgressionPrediction>
    LNDb Finding Classification <tasks/pyhealth.tasks.LNDbFindingClassification>
    LNDb Texture Classification <tasks/pyhealth.tasks.LNDbTextureClassification>
    Cancer Survival Prediction (TCGA) <tasks/pyhealth.tasks.CancerSurvivalPrediction>
    In-Hospital Survival (MIMIC-IV) <tasks/pyhealth.tasks.InHospitalSurvivalMIMIC4>
    First-Day ICU Survival (MIMIC-IV) <tasks/pyhealth.tasks.FirstDayICUSurvivalMIMIC4>
    BCSS Tile Classification <tasks/pyhealth.tasks.BCSSTileClassification>
    BCSS Tissue Segmentation <tasks/pyhealth.tasks.BCSSTissueSegmentation>
    METABRIC Survival Prediction <tasks/pyhealth.tasks.MetabricSurvivalPrediction>
    ABIDE Autism Classification <tasks/pyhealth.tasks.ABIDEAutismClassification>
    Rare-Condition ICU Mortality (KnowRare, MIMIC-IV) <tasks/pyhealth.tasks.KnowRareICUMortalityMIMIC4>
    Rare-Condition ICU Mortality (KnowRare, MIMIC-III) <tasks/pyhealth.tasks.KnowRareICUMortalityMIMIC3>
    Rare-Condition ICU Mortality (KnowRare, eICU) <tasks/pyhealth.tasks.KnowRareICUMortalityEICU>
    KiTS23 Malignancy Classification <tasks/pyhealth.tasks.KiTS23MalignancyClassification>
    KiTS23 Segmentation <tasks/pyhealth.tasks.KiTS23Segmentation>
    Lab Nowcasting (MIMIC-III/IV) <tasks/pyhealth.tasks.LabNowcasting>
    Lab Event Time (MIMIC-III) <tasks/pyhealth.tasks.LabEventTimeMIMIC3>
    COVID-BLUES Frame Classification <tasks/pyhealth.tasks.COVIDBLUESFrameClassification>
    COVID-BLUES Severity Classification <tasks/pyhealth.tasks.COVIDBLUESSeverityClassification>
    TMED-2 Aortic Stenosis Severity <tasks/pyhealth.tasks.tmed2_as>
    ICU Acuity and Therapies (MIMIC-IV) <tasks/pyhealth.tasks.ICUAcuityMIMIC4>
    Brain Tumor MRI Classification <tasks/pyhealth.tasks.BrainTumorMRIClassification>
    Cancer Mutation Burden (TCGA) <tasks/pyhealth.tasks.CancerMutationBurden>
    Alzheimer's Disease Progression (TADPOLE) <tasks/pyhealth.tasks.ADProgressionPrediction>
    SPES Seizure Onset Zone Localization <tasks/pyhealth.tasks.SPESSOZLocalization>
    KEEP clinical histories and co-occurrence <tasks/pyhealth.tasks.keep>
    Survival Preprocessing (SUPPORT2) <tasks/pyhealth.tasks.SurvivalPreprocessSupport2>
    YAIB Tasks (MIMIC-IV) <tasks/pyhealth.tasks.yaib_mimic4>
    YAIB Tasks (MIMIC-III) <tasks/pyhealth.tasks.yaib_mimic3>
    YAIB Tasks (eICU) <tasks/pyhealth.tasks.yaib_eicu>
    TPC Day-One Length of Stay (eICU/MIMIC-IV) <tasks/pyhealth.tasks.tpc_day_one>
    Value Set Completion (VSAC) <tasks/pyhealth.tasks.ValueSetCompletion>
    Value Set Completion, Extended (VSAC) <tasks/pyhealth.tasks.ValueSetCompletionExtended>
    Value Set Pair Classification (VSAC) <tasks/pyhealth.tasks.ValueSetPairClassification>
    Time-to-event survival (GBSG and SUPPORT) <tasks/pyhealth.tasks.survival_time_to_event>
    Discrete-Time Survival (SUPPORT2) <tasks/pyhealth.tasks.DiscreteTimeSurvivalSupport2>
    TCGA RNA-seq Survival Prediction <tasks/pyhealth.tasks.TCGASurvivalPrediction>
    Hourly remaining ICU LOS <tasks/pyhealth.tasks.tpc_eicu>
    Query-Focused EHR Summarization (MIMIC-III) <tasks/pyhealth.tasks.QueryFocusedEHRTask>
    Multi-event survival (Rotterdam) <tasks/pyhealth.tasks.multi_event_survival_rotterdam>
    Vasopressor Onset (MIMIC-III) <tasks/pyhealth.tasks.VasopressorOnsetMIMIC3>
    Vasopressor Onset (MIMIC-IV) <tasks/pyhealth.tasks.VasopressorOnsetMIMIC4>
    Temporal Clinical Outcome Prediction (MIMIC-IV) <tasks/pyhealth.tasks.temporal_outcome_prediction_mimic4>
    Diffmv Length of Stay (eICU) <tasks/pyhealth.tasks.DiffmvLengthOfStayEICU>
    ICU Readmission Prediction (MIMIC-III) <tasks/pyhealth.tasks.ICUReadmissionMIMIC3>
