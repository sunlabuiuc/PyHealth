Tutorials
========================

Tutorial series
---------------

A step-by-step series for PyHealth 2.1, from a first model to contributing to
PyHealth. Each notebook opens in Google Colab, installs PyHealth 2.1.0, and
uses public or synthetic data, so no credentials are needed. Most run on a free
CPU runtime. Tutorials 00, 04 and 07 open on a free T4 GPU runtime and also run
on a CPU (04 and 07 with smaller settings). The same notebooks are listed on
`pyhealth.dev <https://pyhealth.dev/tutorials.html>`_.

.. list-table::
   :widths: 40 60
   :header-rows: 1

   * - Notebook
     - What you will learn
   * - `00. Quickstart: a complete clinical prediction study <https://colab.research.google.com/drive/1KXloapcMeYubw4dT_fPJKTY1pepH2vvl>`_
     - In-hospital mortality from start to finish: data figures, a Table 1 of the cohort, logistic regression, RNN and XGBoost with confidence intervals and calibration, SHAP, subgroups, and every table and figure exported. Opens on a T4 GPU.
   * - `01. Datasets: patients, events and your own data <https://colab.research.google.com/drive/1azBqFS_vrJxoYMxP4M_dAIDcrU92uNDv>`_
     - Exploring patients and events, YAML configs, caching, and loading your own CSV files.
   * - `02. Tasks and processors <https://colab.research.google.com/drive/1ndi6HGnC_l_1s23LUmzcICPgfc-cJn2N>`_
     - Writing your own task and what each processor turns raw values into.
   * - `03. Training and evaluating models properly <https://colab.research.google.com/drive/1dCOzL7JVmxgXqNw4wLny3L3z_L0ivyXi>`_
     - Leakage-free patient splits, early stopping, class imbalance, calibration and bootstrap confidence intervals.
   * - `04. Choosing a model <https://colab.research.google.com/drive/1hHJ1Ll6lQIq95EnRzn3jC9V2XeP-0lU2>`_
     - Logistic regression, MLP, RNN, Transformer, RETAIN and an XGBoost baseline, compared on one patient split. Opens on a T4 GPU.
   * - `05. Interpreting predictions <https://colab.research.google.com/drive/1sS0kvQ51NUue_f4p1mFlsKV6pvhdc_AD>`_
     - Exact TreeSHAP, Integrated Gradients, and checking that explanations are faithful.
   * - `06. Medical codes <https://colab.research.google.com/drive/1P_yEVCeza0SRtvI800fOdfLlhEwg1Wsh>`_
     - Code lookups, ICD-9/ICD-10 translation, CCS and ATC groupers, and code mapping inside tasks.
   * - `07. Clinical text <https://colab.research.google.com/drive/1Q9TrbXxitZ8Cr1R9G2XyWTolooQYq-lg>`_
     - Fine-tuning language models for specialty classification and ICD coding, label distributions, and checks against simple baselines. Opens on a T4 GPU.
   * - `08. Contributing a dataset or task <https://colab.research.google.com/drive/1tuiooZgK-rR50NdCG9Ylq5HNgqSUBwvE>`_
     - Dataset classes, file-based data, tests and the pull request checklist.
   * - `09. AutoImprove: letting agents improve your pipeline <https://colab.research.google.com/github/sunlabuiuc/PyHealth/blob/master/examples/tutorials/series/09_autoimprove.ipynb>`_
     - Agents propose models and settings from your starting pipeline, and new input features from the patients' event history; patient-grouped cross-validation, the one-SE selection rule, what each change contributed, a single test comparison, the run's report, a null-label control, and features as checked JSON specs with a future-blind test. Installs PyHealth from GitHub; about 6 minutes on a CPU.

Competition examples
--------------------

`Novartis breast-cancer progression exploration <https://github.com/sunlabuiuc/PyHealth/tree/master/examples/novartis>`_
maps baseline and longitudinal tables to a custom dataset and survival task,
then compares three PyHealth survival models with XGBoost using registry-only
cross-validation. It targets PyHealth 2.2.0. Participants must sign in to Kaggle,
accept the competition rules themselves and obtain the data through the official
competition page. The example contains code and access instructions with cleared
outputs; it does not redistribute data or provide an offline submission pipeline.

What's new in PyHealth 2.1
--------------------------

Already using PyHealth? Three short notebooks, about 10 minutes each on a free
CPU runtime, walk through the main 2.1 features on runnable examples. For the
full list of changes, see the
`release notes <https://github.com/sunlabuiuc/PyHealth/releases/tag/v2.1.0>`_.

.. list-table::
   :widths: 40 60
   :header-rows: 1

   * - Notebook
     - What you will learn
   * - `1/3. Splits you can trust, runs you can repeat <https://colab.research.google.com/drive/1yqgMaVuGWw6IGjDi6L_S7MHp087A2fWg>`_
     - Leakage-free ``PatientSplit``, four-way splits with a calibration set, and reproducible training.
   * - `2/3. Calibration, confidence intervals and imbalanced outcomes <https://colab.research.google.com/drive/1uzdKvu8Gf5snQI5uURh9iBJojGFduc3F>`_
     - Brier score, observed/expected ratio, calibration slope and intercept, patient-level bootstrap intervals and ``set_pos_weight``.
   * - `3/3. XGBoost with exact explanations, medical-code translation and new processors <https://colab.research.google.com/drive/1rx6J10qVlXbLphG-sn3yhddWXT21uZXK>`_
     - ``XGBoostModel`` with exact TreeSHAP, ICD-9/ICD-10 and CCSR mapping, and ``nested_multihot``.

Earlier tutorials
-----------------

The notebooks below were written for earlier PyHealth versions; prefer the
series above.



`Tutorial 0: Introduction to pyhealth.data <https://colab.research.google.com/drive/17nOzjIjKiAbC8bsntZ3h9xy2Vq4bKpuv?usp=sharing>`_  `[Video] <https://www.youtube.com/watch?v=Nk1itBoLOX8&list=PLR3CNIF8DDHJUl8RLhyOVpX_kT4bxulEV&index=2>`_ 

`Tutorial 1: Introduction to pyhealth.datasets <https://colab.research.google.com/drive/1vI_oljc7rU5ocsC26ITM7HUgD5SGZkFE?usp=sharing>`_  `[Video (PyHealth 1.16)] <https://www.youtube.com/watch?v=c1InKqFJbsI&list=PLR3CNIF8DDHJUl8RLhyOVpX_kT4bxulEV&index=3>`_ 

`Tutorial 2: Introduction to pyhealth.tasks <https://colab.research.google.com/drive/1QB0acnGb-wOuK53UNSgHxjCW74QeYjUl?usp=sharing>`_  `[Video (PyHealth 1.16)] <https://www.youtube.com/watch?v=CxESe1gYWU4&list=PLR3CNIF8DDHJUl8RLhyOVpX_kT4bxulEV&index=4>`_ 

`Tutorial 3: Introduction to pyhealth.models <https://colab.research.google.com/drive/1cUTSfFL1wLUXDBtJGTAWntolvcmxrDGo?usp=drive_link>`_  `[Video] <https://www.youtube.com/watch?v=fRc0ncbTgZA&list=PLR3CNIF8DDHJUl8RLhyOVpX_kT4bxulEV&index=6>`_ 

`Tutorial 4: Introduction to pyhealth.trainer <https://colab.research.google.com/drive/1up_SL0BxxHPO9pmjKQ98w1GbpiB7LySp?usp=drive_link>`_  `[Video] <https://www.youtube.com/watch?v=5Hyw3of5pO4&list=PLR3CNIF8DDHJUl8RLhyOVpX_kT4bxulEV&index=7>`_ 

`Tutorial 5: Introduction to pyhealth.metrics <https://colab.research.google.com/drive/1bO0h5BR62_kQ7zFOgzQmt5vb8jqJ0rV-?usp=drive_link>`_  `[Video] <https://www.youtube.com/watch?v=d-Kx_xCwre4&list=PLR3CNIF8DDHJUl8RLhyOVpX_kT4bxulEV&index=8>`_

`Tutorial 6: Introduction to pyhealth.tokenizer <https://colab.research.google.com/drive/1jhJ11MLUafhflQAz8HSrWiOEYlIhhvc_?usp=sharing>`_ `[Video] <https://www.youtube.com/watch?v=CeXJtf0lfs0&list=PLR3CNIF8DDHJUl8RLhyOVpX_kT4bxulEV&index=10>`_

`Tutorial 7: Introduction to pyhealth.medcode <https://colab.research.google.com/drive/1Tw1AUS53fotH1EYr4Abp7qYN3zDBeUbC?usp=drive_link>`_ `[Video] <https://www.youtube.com/watch?v=MmmfU6_xkYg&list=PLR3CNIF8DDHJUl8RLhyOVpX_kT4bxulEV&index=9>`_


Data Access Guide
=======================

For information on how to access and download the datasets supported by PyHealth, please refer to our `Datasets Overview Notebook <https://github.com/sunlabuiuc/PyHealth/blob/main/examples/datasets_overview.ipynb>`_.

Additionally, for detailed tutorials on accessing PhysioNet and MIMIC datasets, see the `Getting MIMIC access` section of the `DL4H course instructions <https://docs.google.com/document/d/1NHgXzSPINafSg8Cd_whdfSauFXgh-ZflZIw5lu6k2T0/edit?tab=t.5pba851jxeg6>`_.


`Pipeline 1: Chest Xray Classification <https://colab.research.google.com/drive/18vK23gyI1LjWbTgkq4f99yDZA3A7Pxp9?usp=sharing>`_ 

`Pipeline 2: Medical Coding <https://colab.research.google.com/drive/1ThYP_5ng5xPQwscv5XztefkkoTruhjeK?usp=sharing>`_ 

`Pipeline 3: Medical Transcription Classification <https://colab.research.google.com/drive/1bjk_IArc2ZmXGR6u6Qzyf7kh70RdiY9c?usp=sharing>`_ 

`Pipeline 4: Mortality Prediction <https://colab.research.google.com/drive/1b9xRbxUz-HLzxsrvxdsdJ868ajGQCY6U?usp=sharing>`_ 

`Pipeline 5: Readmission Prediction <https://colab.research.google.com/drive/1h0pAymUlPQfkLFryI9QI37-HAW1tRxGZ?usp=sharing>`_ 

.. `Pipeline 5: Phenotype Prediction <https://colab.research.google.com/drive/10CSb4F4llYJvv42yTUiRmvSZdoEsbmFF>`_ 

Multimodal & Smart Processors
------------------------------

These examples demonstrate PyHealth's unified multimodal architecture using
:class:`~pyhealth.processors.TemporalFeatureProcessor` subclasses and
:class:`~pyhealth.models.UnifiedMultimodalEmbeddingModel`.

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Notebook / File
     - Description
   * - ``smart_processor_clinical_text_tutorial.ipynb``
     - End-to-end tutorial: HuggingFace tokenizer inside ``TupleTimeTextProcessor``,
       canonical ``("tuple_time_text", kwargs)`` schema form, EmbeddingModel with 3D inputs,
       and gradient flow through BERT-tiny in ``MLP``, ``Transformer``, ``RNN``, ``MultimodalRNN``
   * - ``examples/`` (see ``time_image_processor``\* files)
     - ``TimeImageProcessor`` for serial chest X-rays with timestamps

**Key APIs:**

- :class:`~pyhealth.processors.TemporalFeatureProcessor` — ABC for all temporal processors
- :class:`~pyhealth.processors.ModalityType` — ``CODE / TEXT / IMAGE / NUMERIC / AUDIO / SIGNAL``
- :class:`~pyhealth.processors.TemporalTimeseriesProcessor` — timeseries with preserved timestamps
- :func:`~pyhealth.datasets.collate_temporal` — universal DataLoader collator for dict-output processors
- :class:`~pyhealth.models.UnifiedMultimodalEmbeddingModel` — temporally-aligned multimodal sequence embeddings


----------

Additional Examples
===================

.. note::
   The examples below were updated for PyHealth 2.1 in the examples cleanup
   (November 2026) and smoke-run on demo or synthetic data. Each header says
   which dataset the example needs and how to try it without credentials
   (usually by pointing it at the demo data in ``test-resources/core/``). The
   few examples with a step that doesn't run yet say so here and in their
   header. Examples added later may not follow this yet. Older examples that
   no longer run, or that duplicate a maintained one, are archived in
   ``examples/old/`` and are not listed here.

The ``examples/`` directory contains additional code examples demonstrating various tasks, models, and techniques. These examples show how to use PyHealth in real-world scenarios.

**Browse all examples online**: https://github.com/sunlabuiuc/PyHealth/tree/master/examples

Mortality Prediction
--------------------

These examples are located in ``examples/mortality_prediction/``.

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Example File
     - Description
   * - ``mortality_prediction/mortality_mimic3_rnn.py``
     - RNN for mortality prediction on MIMIC-III
   * - ``mortality_prediction/mortality_mimic3_stagenet.py``
     - StageNet for mortality prediction on MIMIC-III
   * - ``mortality_prediction/mortality_mimic3_adacare.ipynb``
     - AdaCare for mortality prediction on MIMIC-III (notebook)
   * - ``mortality_prediction/mortality_mimic3_agent.py``
     - Agent model for mortality prediction on MIMIC-III
   * - ``mortality_prediction/mortality_mimic3_concare.py``
     - ConCare for mortality prediction on MIMIC-III
   * - ``mortality_prediction/mortality_mimic3_grasp.py``
     - GRASP for mortality prediction on MIMIC-III
   * - ``mortality_prediction/mortality_mimic3_tcn.py``
     - Temporal Convolutional Network for mortality prediction
   * - ``mortality_prediction/mortality_mimic4_stagenet_v2.py``
     - StageNet for mortality prediction on MIMIC-IV (v2)

Readmission Prediction
----------------------

These examples are located in ``examples/readmission/``.

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Example File
     - Description
   * - ``readmission/readmission_mimic3_rnn.py``
     - RNN for readmission prediction on MIMIC-III
   * - ``readmission/readmission_mimic3_fairness.py``
     - Fairness-aware readmission prediction on MIMIC-III
   * - ``readmission/readmission_omop_rnn.py``
     - RNN for readmission prediction on OMOP dataset

Survival Prediction
-------------------

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Example File
     - Description
   * - ``survival_preprocess_support2_demo.py``
     - Survival probability prediction preprocessing with SUPPORT2 dataset. Demonstrates feature extraction (demographics, vitals, labs, scores, comorbidities) and ground truth survival probability labels for 2-month and 6-month horizons. Shows how to decode processed tensors back to human-readable features.

Drug Recommendation
-------------------

These examples are located in ``examples/drug_recommendation/``.

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Example File
     - Description
   * - ``drug_recommendation/drug_recommendation_mimic3_safedrug.py``
     - SafeDrug for drug recommendation on MIMIC-III
   * - ``drug_recommendation/drug_recommendation_mimic3_molerec.py``
     - MoleRec for drug recommendation on MIMIC-III
   * - ``drug_recommendation/drug_recommendation_mimic3_gamenet.py``
     - GAMENet for drug recommendation on MIMIC-III
   * - ``drug_recommendation/drug_recommendation_mimic3_transformer.py``
     - Transformer for drug recommendation on MIMIC-III
   * - ``drug_recommendation/drug_recommendation_mimic3_micron.py``
     - MICRON for drug recommendation on MIMIC-III
   * - ``drug_recommendation/drug_recommendation_mimic4_gamenet.py``
     - GAMENet for drug recommendation on MIMIC-IV
   * - ``drug_recommendation/drug_recommendation_mimic4_retain.py``
     - RETAIN for drug recommendation on MIMIC-IV
   * - ``drug_recommendation/drug_recommendation_eicu_transformer.py``
     - Transformer for drug recommendation on eICU

EEG and Sleep Analysis
----------------------

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Example File
     - Description
   * - ``eeg/sleep_staging/sleep_staging_sleepEDF_contrawr.py``
     - SparcNet for sleep staging on SleepEDF (despite the file name;
       ContraWR is a drop-in swap)
   * - ``eeg/sleep_staging/contrawr_sleepedf.ipynb``
     - ContraWR for sleep staging on SleepEDF (notebook)
   * - ``eeg/eeg_models/SparcNet_eeg_events_classification.py``
     - SparcNet for EEG event classification on TUEV
   * - ``eeg/eeg_models/SparcNet_eeg_abnormal_classification.py``
     - SparcNet for EEG abnormality detection on TUAB

Image Analysis (Chest X-Ray)
----------------------------

These examples are located in ``examples/cxr/``.

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Example File
     - Description
   * - ``cxr/covid19cxr_tutorial.py``
     - ViT training and conformal prediction for COVID-19 CXR (its Chefer
       interpretability step currently fails; see the file's header)
   * - ``cxr/covid19cxr_conformal.py``
     - Conformal prediction for COVID-19 CXR classification
   * - ``cxr/cnn_cxr.ipynb``
     - CNN for chest X-ray classification (notebook)
   * - ``cxr/chestxray14_binary_classification.ipynb``
     - Binary classification on ChestX-ray14 dataset (notebook)
   * - ``cxr/chestxray14_multilabel_classification.ipynb``
     - Multi-label classification on ChestX-ray14 dataset (notebook)
   * - ``cxr/ChestXrayClassificationWithSaliency.ipynb``
     - Chest X-ray classification with saliency maps (notebook)
   * - ``cxr/chextXray_image_generation_VAE.py``
     - VAE for chest X-ray image generation
   * - ``cxr/vae_cxr_synthetic.ipynb``
     - Synthetic image VAE (no download needed)
   * - ``cxr/vae_cxr_chestxray14.ipynb``
     - ChestXray14 conditional image VAE
   * - ``mortality_prediction/vae_ehr_sequences.ipynb``
     - EHR code-sequence VAE
   * - ``cxr/ChestXray-image-generation-GAN.ipynb``
     - GAN for chest X-ray image generation (notebook)

Interpretability
----------------

These examples are located in ``examples/interpretability/``.

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Example File
     - Description
   * - ``interpretability/integrated_gradients_mortality_mimic4_stagenet.py``
     - Integrated Gradients for StageNet interpretability
   * - ``interpretability/deeplift_stagenet_mimic4.py``
     - DeepLift attributions for StageNet on MIMIC-IV
   * - ``interpretability/gim_stagenet_mimic4.py``
     - GIM attributions for StageNet on MIMIC-IV
   * - ``interpretability/gim_transformer_mimic4.py``
     - GIM attributions for Transformer on MIMIC-IV
   * - ``interpretability/shap_stagenet_mimic4.py``
     - SHAP attributions for StageNet on MIMIC-IV
   * - ``interpretability/interpretability_metrics.py``
     - Evaluating attribution methods with metrics

Patient Linkage
---------------

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Example File
     - Description
   * - ``patient_linkage_mimic3_medlink.py``
     - MedLink for patient record linkage on MIMIC-III

Length of Stay
--------------

These examples are located in ``examples/length_of_stay/``.

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Example File
     - Description
   * - ``length_of_stay/length_of_stay_mimic3_rnn.py``
     - RNN for length of stay prediction on MIMIC-III
   * - ``length_of_stay/length_of_stay_mimic4_rnn.py``
     - RNN for length of stay prediction on MIMIC-IV

Advanced Topics
---------------

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Example File
     - Description
   * - ``omop_dataset_demo.py``
     - Working with OMOP Common Data Model
   * - ``medcode.py``
     - Medical code vocabulary and mappings
   * - ``benchmark_ehrshot_xgboost.ipynb``
     - EHRShot benchmark with XGBoost (notebook)

Notebooks (Interactive)
------------------------

.. list-table::
   :widths: 50 50
   :header-rows: 1

   * - Notebook File
     - Description
   * - ``tutorial_stagenet_comprehensive.ipynb``
     - Comprehensive StageNet tutorial
   * - ``mortality_prediction/timeseries_mimic4.ipynb``
     - Time series analysis on MIMIC-IV
   * - ``transformer_mimic4.ipynb``
     - Transformer models on MIMIC-IV
   * - ``cnn_mimic4.ipynb``
     - CNN models on MIMIC-IV
   * - ``gat_mimic4.ipynb``
     - Graph Attention Networks on MIMIC-IV
   * - ``gcn_mimic4.ipynb``
     - Graph Convolutional Networks on MIMIC-IV
   * - ``drug_recommendation/safedrug_mimic3.ipynb``
     - SafeDrug interactive notebook
   * - ``molerec_mimic3.ipynb``
     - MoleRec interactive notebook


----------
