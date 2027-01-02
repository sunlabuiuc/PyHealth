Datasets
===============

Getting Started
---------------

New to PyHealth datasets? Start here:

- **Browse datasets**: `pyhealth.dev/datasets <https://pyhealth.dev/datasets.html>`_ has a card per dataset with a quick-start snippet, how to get the data, and its tasks
- **Tutorial**: `Introduction to pyhealth.datasets <https://colab.research.google.com/drive/1vI_oljc7rU5ocsC26ITM7HUgD5SGZkFE?usp=sharing>`_ | `Video (PyHealth 1.6) <https://www.youtube.com/watch?v=c1InKqFJbsI&list=PLR3CNIF8DDHJUl8RLhyOVpX_kT4bxulEV&index=3>`_

This tutorial covers:

- How to load and work with any PyHealth dataset (MIMIC-III, MIMIC-IV, eICU, OMOP, and many more)
- Understanding the ``BaseDataset`` structure and patient representation
- Parsing raw EHR data into standardized PyHealth format
- Accessing patient records, visits, and clinical events
- Dataset splitting for train/validation/test sets

**Data Access**: See `Accessing the Data`_ below for where to download every dataset and what access each one needs. For MIMIC specifically, the :doc:`../how_to_contribute` guide's "Data Access for Testing" section covers:

- Getting MIMIC credentialing through PhysioNet
- Using openly available demo datasets (MIMIC-III Demo, MIMIC-IV Demo)
- Working with synthetic data for testing

How PyHealth Loads Data
------------------------

When you initialise a dataset, PyHealth reads the raw CSV or Parquet files
using Polars, joins the tables according to a YAML schema, and writes a
compact ``global_event_df.parquet`` cache to disk. On subsequent runs with
the same configuration it reads from cache rather than re-parsing the source
files, so startup is fast.

"The same configuration" means the same root, tables, dataset name and dev flag,
the same YAML config, and unchanged source files: the cache key includes a hash of
the config and the size and modification time of every source file the requested
tables read. Editing the YAML or rewriting a source file (even at the same path)
therefore builds a fresh cache instead of silently reusing a stale one. Old cache
folders are left in place; delete them to reclaim disk space.

Temporary files (such as downloaded remote source tables) go to folders
under ``tmp/`` in the cache directory. Each dataset removes only the folders it
created, so a job that finishes does not delete the temporary files of another
job using the same ``cache_dir``.

Event-table building runs in-process with Polars's thread pool rather than
``num_workers`` (which controls ``set_task()`` multiprocessing workers). On
large datasets, set ``POLARS_MAX_THREADS`` before importing ``pyhealth`` (for
example, ``POLARS_MAX_THREADS=4``) to cap memory usage.

Task caches and when to clear them
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``set_task()`` caches its output under ``tasks/`` in the dataset's cache
directory, in two layers:

- ``tasks/<task_name>_<hash>/task_df.ld`` holds the raw samples the task
  returned. The hash covers the task's attributes (its constructor arguments
  and anything else set on ``self``) and its ``input_schema`` and
  ``output_schema``.
- ``samples_<hash>.ld`` inside it holds the processed samples. This hash also
  covers any processors you passed in, the split (with ``set_task(split=...)``)
  and the storage format.

So changing a task argument, a schema, the processors or the split gives a new
cache automatically. **Editing the task's code does not**: the hash does not see
the body of ``__call__``. Neither does upgrading PyHealth to a version whose
task or processor code changed. In those cases the old samples are reused
without a warning. Clear the cache to rebuild them:

.. code-block:: python

    dataset.clear_task_cache(task)   # this task's samples only
    dataset.clear_cache()            # the event table and every task's samples

``clear_task_cache()`` returns ``False`` when there was nothing to delete.
Both delete only the cache of this dataset configuration; other
configurations, and other datasets sharing ``cache_dir``, keep theirs. Close
any :class:`~pyhealth.datasets.SampleDataset` built from the deleted cache
first, because it reads its files lazily.

Deleting the folders by hand works too. ``dataset.cache_dir`` is this
configuration's folder, and its task caches are under ``tasks/``.

The result is a :class:`~pyhealth.datasets.BaseDataset` — a structured
patient→event tree. It is different from a PyTorch Dataset: it has no integer
length and you cannot index into it with ``dataset[i]``. Think of it as a
queryable dictionary of patient records. To turn it into something a model
can train on, you call ``dataset.set_task()`` (see :doc:`tasks`), which
returns a :class:`~pyhealth.datasets.SampleDataset` that *is* indexable and
DataLoader-ready.

From BaseDataset to SampleDataset
-----------------------------------

``BaseDataset`` and ``SampleDataset`` serve different roles and are not
interchangeable:

- **BaseDataset** is a queryable patient registry. It holds the raw
  patient→visit→event tree loaded from disk. You cannot index into it like a
  list — it has no integer length and is not DataLoader-ready.
- **SampleDataset** is a PyTorch-compatible streaming dataset returned by
  ``dataset.set_task()``. Each element is a fully processed feature
  dictionary that a model can consume directly.

The conversion happens in one call:

.. code-block:: python

    import torch
    from pyhealth.datasets import MIMIC3Dataset
    from pyhealth.tasks import MortalityPredictionMIMIC3

    dataset = MIMIC3Dataset(root="...", tables=["diagnoses_icd"])
    samples = dataset.set_task(MortalityPredictionMIMIC3())
    # `samples` is a SampleDataset — pass it straight to a DataLoader
    loader = torch.utils.data.DataLoader(samples, batch_size=32)

Under the hood, ``set_task()`` runs a ``SampleBuilder`` that fits feature
processors (tokenisers, label encoders, etc.) across the full dataset, then
writes compressed, chunked sample files to disk via
`litdata <https://github.com/Lightning-AI/litdata>`_. A companion
``schema.pkl`` stores the fitted processors so the dataset can be reloaded in
future runs without re-fitting.

``SampleDataset`` also exposes two convenience lookups built during fitting:

- ``samples.patient_to_index`` — maps a patient ID to all sample indices for
  that patient.
- ``samples.record_to_index`` — maps a visit/record ID to the sample indices
  for that visit.

Calling ``samples.subset(...)`` rebuilds both lookups with indices local to the
new dataset, so they remain valid after repeated splitting.

Calling ``close()`` preserves reusable task caches. Disk-backed datasets created
by ``create_sample_dataset()`` own a temporary directory and remove it on close.

.. note::
   Subsets (from ``subset()``, ``split_by_patient`` and ``set_task(split=...)``)
   read with litdata's POSIX-fast mmap reads turned off (litdata 0.2.68+);
   the full dataset keeps them. POSIX-fast caches per run of consecutive
   indices instead of per chunk file. A patient-level split has thousands of
   such runs over a few files, so with it on in litdata 0.2.76, iterating a
   training part takes ~20x longer (43 s vs 2 s for 140k samples).

For testing or small cohorts you can skip the disk step entirely using
``InMemorySampleDataset``, which holds all processed samples in RAM and is
returned by default from ``create_sample_dataset()``.

.. note::
   Building a custom dataset or bringing your own data?
   See :doc:`../tutorials` (Tutorial 1) for a step-by-step walkthrough, and
   the `config.yaml for Custom Datasets`_ section below for the schema format.

Native Datasets vs Custom Datasets
------------------------------------

PyHealth includes native support for many standard healthcare databases — including
MIMIC-III, MIMIC-IV, eICU, OMOP, and many others (see the full list in `Available Datasets`_
below). All of these come with built-in schema definitions so you
can load them with just a root path and a list of tables:

.. code-block:: python

    from pyhealth.datasets import MIMIC3Dataset

    if __name__ == '__main__':
        dataset = MIMIC3Dataset(
            root="/data/physionet.org/files/mimiciii/1.4",
            tables=["diagnoses_icd", "procedures_icd", "prescriptions"],
            cache_dir=".cache",
            dev=True,   # use 1 000 patients while exploring
        )

For any other data source — a custom patient registry, an institutional cohort,
or a non-EHR dataset — you create a subclass of ``BaseDataset`` and provide a
``config.yaml`` file that describes your table structure.

Initialization Parameters
--------------------------

- **root** — path to the directory containing the raw data files. For MIMIC-IV
  specifically, use ``ehr_root`` instead of ``root``.
- **tables** — the table names you want to load, e.g.
  ``["diagnoses_icd", "labevents"]``. Only these tables will be accessible in
  patient queries downstream.
- **config_path** — path to the YAML configuration file. Some built-in
  datasets, such as MIMIC-III, let you supply your own file with ``config_path``.
- **cache_dir** — where to store the cached Parquet and LitData files. PyHealth
  appends a UUID derived from your configuration, so different setups never
  overwrite each other. If you leave it out, PyHealth uses your user cache
  folder (e.g. ``~/Library/Caches/pyhealth`` on macOS, ``~/.cache/pyhealth`` on
  Linux) and logs a warning naming it — see *Working with identified data* below.
- **num_workers** — parallel processes for data loading. Increasing this can
  speed up ``set_task()`` on large datasets.
- **dev** — when ``True``, PyHealth caps the dataset at 1 000 patients. This
  is very useful during development because it makes each iteration complete in
  seconds rather than minutes. Switch to ``dev=False`` for your final training
  run.

Working with identified data
----------------------------

The dataset cache holds **processed copies of your source data**: the event
table every patient's events are read from, and the samples each ``set_task()``
produces. For identified clinical data (PHI), that cache must live in storage
approved for the data, not in a personal cache folder.

- Always pass ``cache_dir`` pointing inside your project's controlled storage:

  .. code-block:: python

      dataset = MIMIC4Dataset(ehr_root=..., ehr_tables=[...],
                              cache_dir="/secure/project/pyhealth_cache")

- To make a forgotten ``cache_dir`` an error instead of a warning, set an
  environment variable for the project (in your job script, ``.env`` or shell):

  .. code-block:: bash

      export PYHEALTH_REQUIRE_CACHE_DIR=1

  Any dataset created without ``cache_dir`` then raises ``ValueError`` before
  writing anything.

- ``create_sample_dataset(..., in_memory=False)`` writes samples to the system
  temporary folder; keep the default ``in_memory=True`` for identified data, or
  build the ``SampleDataset`` at a path you control.

config.yaml for Custom Datasets
---------------------------------

If you are bringing your own data, the YAML file tells PyHealth which column
is the patient identifier, which column is the timestamp, and which other
columns to include as event attributes:

.. code-block:: yaml

    tables:
      my_table:
        file_path: relative/path/to/file.csv
        patient_id: subject_id
        timestamp: charttime
        timestamp_format: "%Y-%m-%d %H:%M:%S"
        attributes:
          - icd_code
          - value
          - itemid
        join: []   # optional table joins

All attribute column names are lowercased internally, so ``ICD_CODE`` in
your CSV becomes ``icd_code`` in your code.

Querying Patients and Events
-----------------------------

Once a dataset is loaded, you can explore it using these methods:

.. code-block:: python

    dataset.unique_patient_ids          # all patient IDs as a list of strings
    dataset.get_patient("p001")         # retrieve one Patient object
    dataset.iter_patients()             # iterate over all patients
    dataset.stats()                     # print patient and event counts

Patient records are accessed through ``get_events()``, which supports
temporal filtering and attribute-level filters:

.. code-block:: python

    events = patient.get_events(
        event_type="diagnoses_icd",             # table name from your config
        start=datetime(2020, 1, 1),             # optional: exclude earlier events
        end=datetime(2020, 6, 1),               # optional: exclude later events
        filters=[("icd_code", "==", "250.00")], # optional: attribute conditions
    )

Each event in the returned list has:

- ``event.timestamp`` — a Python ``datetime`` object. PyHealth normalises all
  timestamp columns (``charttime``, ``admittime``, etc.) into this single
  property, so this is what you should use regardless of what the original
  column was called.
- ``event.icd_code``, ``event["icd_code"]``, ``event.attr_dict`` — different
  ways to access the other attributes. All attribute names are lowercase.

Shuffling and Reproducibility
-----------------------------

``get_dataloader(dataset, batch_size, shuffle=True, seed=None)`` gives each
loader its own shuffle order: the same ``seed`` gives the same sequence of
epoch orders, a different seed a different one, and each epoch is reshuffled.
With ``seed=None`` the seed is drawn from torch's random generator when the
loader is created, so ``torch.manual_seed(...)`` alone makes runs
reproducible. This also holds with ``num_workers > 0``. Each loader applies
its own settings to the dataset at the start of every pass, so an unshuffled
evaluation loader on a training dataset leaves the training loader shuffling;
just don't iterate two loaders over one dataset at the same time. See the
Trainer docs for the full checklist.

Things to Watch Out For
------------------------

A few patterns that commonly trip up new users:

**BaseDataset vs SampleDataset.** Models expect a ``SampleDataset`` (the
output of ``set_task()``), not the raw ``BaseDataset``. Passing the wrong one
will raise an error. If you see an ``AttributeError`` about ``input_schema``
or ``output_schema``, this is likely the cause.

**Timestamp attribute names.** Writing ``event.charttime`` will raise an
``AttributeError`` because PyHealth remaps that column to ``event.timestamp``.
The same applies to ``admittime``, ``starttime``, or whatever the original
column was called.

**Column name casing.** PyHealth lowercases all column names at load time.
Even if your source CSV has ``ICD_CODE``, you access it as ``event.icd_code``.

**dev=True in production.** The ``dev`` flag is great for exploring data but
it caps the dataset at 1 000 patients. Remember to switch to ``dev=False``
before running a full training job.

**Multiprocessing guard.** Scripts that call ``set_task()`` should wrap their
top-level code in ``if __name__ == '__main__':``. See :doc:`tasks` for details.

Accessing the Data
------------------

PyHealth does not ship any data: you download each dataset from its source and pass the folder as ``root``. The table shows what each source needs before you can download. Every dataset page also has a **Getting the data** section in its class docstring, covering the download command and the folder ``root`` should point to.

- **Open**: download directly, sometimes after a free account.
- **Restricted / request**: free, but you must sign a data use agreement or have a request approved.
- **Credentialed**: needs `PhysioNet credentialing <https://physionet.org/settings/credentialing/>`_ (or the source's equivalent) plus CITI human-subjects training, then a signed DUA for each dataset. Approval usually takes days to weeks, so start with an open demo if one is listed.

**Auto-download** means the class accepts ``download=True``.

.. list-table::
   :header-rows: 1
   :widths: 24 18 18 12 28

   * - Dataset
     - Access
     - Source
     - Auto-download
     - Open demo / subset
   * - :doc:`MIMIC-III <datasets/pyhealth.datasets.MIMIC3Dataset>`
     - Credentialed
     - `PhysioNet <https://physionet.org/content/mimiciii/1.4/>`__
     - No
     - `MIMIC-III demo <https://physionet.org/content/mimiciii-demo/1.4/>`__
   * - :doc:`MIMIC-IV (EHR, note, CXR, ED) <datasets/pyhealth.datasets.MIMIC4Dataset>`
     - Credentialed
     - `PhysioNet <https://physionet.org/content/mimiciv/>`__
     - No
     - `MIMIC-IV demo <https://physionet.org/content/mimic-iv-demo/2.2/>`__, `ED demo <https://physionet.org/content/mimic-iv-ed-demo/>`__
   * - :doc:`MIMIC-IV on FHIR <datasets/pyhealth.datasets.MIMIC4FHIR>`
     - Credentialed
     - `PhysioNet <https://physionet.org/content/mimic-iv-fhir/2.1/>`__
     - No
     - `FHIR demo <https://physionet.org/content/mimic-iv-fhir-demo/2.1.0/>`__
   * - :doc:`MIMIC-Extract <datasets/pyhealth.datasets.MIMICExtractDataset>`
     - Credentialed (MIMIC-III)
     - `GitHub <https://github.com/MLforHealth/MIMIC_Extract>`__
     - No
     - —
   * - :doc:`eICU-CRD <datasets/pyhealth.datasets.eICUDataset>`
     - Credentialed
     - `PhysioNet <https://physionet.org/content/eicu-crd/2.0/>`__
     - No
     - `eICU demo <https://physionet.org/content/eicu-crd-demo/2.0.1/>`__
   * - :doc:`PhysioNet De-ID <datasets/pyhealth.datasets.PhysioNetDeIDDataset>`
     - Credentialed
     - `PhysioNet <https://physionet.org/content/deidentifiedmedicaltext/1.0/>`__
     - No
     - —
   * - :doc:`IIIC (SPaRCNet) <datasets/pyhealth.datasets.IIICDataset>`
     - Credentialed
     - `BDSP <https://bdsp.io/content/bdsp-sparcnet/>`__
     - No
     - —
   * - :doc:`DREAMT <datasets/pyhealth.datasets.DREAMTDataset>`
     - Restricted (DUA)
     - `PhysioNet <https://physionet.org/content/dreamt/>`__
     - No
     - —
   * - :doc:`EHRSHOT <datasets/pyhealth.datasets.EHRShotDataset>`
     - Restricted (DUA)
     - `Redivis <https://redivis.com/datasets/53gc-8rhx41kgt>`__
     - No
     - —
   * - :doc:`SHHS <datasets/pyhealth.datasets.SHHSDataset>`
     - Restricted (request)
     - `NSRR <https://sleepdata.org/datasets/shhs>`__
     - No
     - —
   * - :doc:`NCH Sleep DataBank <datasets/pyhealth.datasets.NCHSleepDataset>`
     - Restricted (request)
     - `NSRR <https://sleepdata.org/datasets/nchsdb>`__
     - No
     - —
   * - :doc:`CHAT <datasets/pyhealth.datasets.CHATDataset>`
     - Restricted (request)
     - `NSRR <https://sleepdata.org/datasets/chat>`__
     - No
     - —
   * - :doc:`TUAB / TUEV <datasets/pyhealth.datasets.TUABDataset>`
     - Free, request form
     - `TUH EEG <https://isip.piconepress.com/projects/nedc/html/tuh_eeg/>`__
     - No
     - —
   * - :doc:`COSMIC <datasets/pyhealth.datasets.COSMICDataset>`
     - Registration / license
     - `Sanger <https://cancer.sanger.ac.uk/cosmic/download>`__
     - No
     - —
   * - :doc:`GWAS Proxy Simulation <datasets/pyhealth.datasets.GWASProxySimDataset>`
     - Simulated
     - `Mukherjee et al. 2025 <https://proceedings.mlr.press/v287/mukherjee25a.html>`__
     - Yes (simulates on first use)
     - —
   * - :doc:`Risk Progression Simulation <datasets/pyhealth.datasets.RiskProgressionSimDataset>`
     - Simulated
     - `Noroozizadeh et al. 2023 <https://proceedings.mlr.press/v225/noroozizadeh23a.html>`__
     - Yes (simulates on first use)
     - —
   * - :doc:`VSAC <datasets/pyhealth.datasets.VSACDataset>`
     - Free UMLS license
     - `NLM <https://vsac.nlm.nih.gov>`__
     - Via ``download_expansions`` (API key)
     - —
   * - :doc:`COVID-19 Radiography <datasets/pyhealth.datasets.COVID19CXRDataset>`
     - Open (Kaggle account)
     - `Kaggle <https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database>`__
     - No
     - —
   * - :doc:`PMData <datasets/pyhealth.datasets.PMDataDataset>`
     - Open (CC BY-NC 4.0)
     - `Simula <https://datasets.simula.no/pmdata/>`__
     - No
     - —
   * - :doc:`ISIC 2019 <datasets/pyhealth.datasets.ISIC2019Dataset>`
     - Open (CC BY-NC 4.0)
     - `ISIC <https://challenge.isic-archive.com/data/#2019>`__
     - Yes
     - —
   * - :doc:`ISIC 2020 (SIIM-ISIC melanoma) <datasets/pyhealth.datasets.ISIC2020Dataset>`
     - Open (CC BY-NC 4.0)
     - `ISIC <https://challenge2020.isic-archive.com/>`__
     - Yes
     - —
   * - :doc:`Medical Transcriptions <datasets/pyhealth.datasets.MedicalTranscriptionsDataset>`
     - Open (Kaggle account)
     - `Kaggle <https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions>`__
     - No
     - —
   * - :doc:`MedLingo <datasets/pyhealth.datasets.MedLingoDataset>`
     - Open (no license; not redistributed)
     - `GitHub <https://github.com/Flora-jia-jfr/diagnosing_our_datasets>`__
     - No
     - —
   * - :doc:`MedNLI <datasets/pyhealth.datasets.MedNLIDataset>`
     - Credentialed
     - `PhysioNet <https://physionet.org/content/mednli/1.0.0/>`__
     - No
     - —
   * - :doc:`PhysioNet/CinC 2020 (Cardiology) <datasets/pyhealth.datasets.CardiologyDataset>`
     - Open
     - `PhysioNet <https://physionet.org/content/challenge-2020/1.0.2/>`__
     - No
     - —
   * - :doc:`PhysioNet/CinC 2012 <datasets/pyhealth.datasets.PhysioNet2012Dataset>`
     - Open
     - `PhysioNet <https://physionet.org/content/challenge-2012/1.0.0/>`__
     - Yes
     - —
   * - :doc:`PhysioNet/CinC 2019 (Sepsis) <datasets/pyhealth.datasets.PhysioNet2019Dataset>`
     - Open
     - `PhysioNet <https://physionet.org/content/challenge-2019/1.0.0/>`__
     - Yes
     - —
   * - :doc:`MIT-BIH Arrhythmia <datasets/pyhealth.datasets.MITBIHDataset>`
     - Open
     - `PhysioNet <https://physionet.org/content/mitdb/1.0.0/>`__
     - No
     - —
   * - :doc:`PTB-XL <datasets/pyhealth.datasets.PTBXLDataset>`
     - Open
     - `PhysioNet <https://physionet.org/content/ptb-xl/1.0.3/>`__
     - No
     - —
   * - :doc:`Chapman-Shaoxing 12-lead ECG <datasets/pyhealth.datasets.ChapmanShaoxingDataset>`
     - Open
     - `PhysioNet <https://physionet.org/content/ecg-arrhythmia/1.0.0/>`__
     - No
     - —
   * - :doc:`Sleep-EDF <datasets/pyhealth.datasets.SleepEDFDataset>`
     - Open
     - `PhysioNet <https://physionet.org/content/sleep-edfx/1.0.0/>`__
     - No
     - —
   * - :doc:`CHB-MIT <datasets/pyhealth.datasets.CHBMITDataset>`
     - Open
     - `PhysioNet <https://physionet.org/content/chbmit/1.0.0/>`__
     - No
     - —
   * - :doc:`Helsinki Neonatal EEG <datasets/pyhealth.datasets.HelsinkiNeonatalDataset>`
     - Open
     - `Zenodo <https://zenodo.org/records/4940267>`__
     - No
     - —
   * - :doc:`EEG Motor Movement/Imagery <datasets/pyhealth.datasets.EEGBCIDataset>`
     - Open
     - `PhysioNet <https://physionet.org/content/eegmmidb/1.0.0/>`__
     - Yes
     - —
   * - :doc:`HMC Sleep Staging <datasets/pyhealth.datasets.HMCDataset>`
     - Open
     - `PhysioNet <https://physionet.org/content/hmc-sleep-staging/1.1/>`__
     - No
     - —
   * - :doc:`BCI Competition IV 2a <datasets/pyhealth.datasets.BCICompetitionIV2aDataset>`
     - Open (CC BY-ND)
     - `BNCI Horizon <https://bnci-horizon-2020.eu/database/data-sets>`__
     - Yes
     - —
   * - :doc:`HBN-EEG (100 Hz releases) <datasets/pyhealth.datasets.HBNEEGDataset>`
     - Open (CC-BY-SA 4.0)
     - `EEG Challenge 2025 <https://eeg2025.github.io/data/>`__
     - Yes (mini releases)
     - Mini releases, 20 participants each
   * - :doc:`HUP iEEG (epilepsy surgery) <datasets/pyhealth.datasets.HUPiEEGDataset>`
     - Open
     - `OpenNeuro <https://openneuro.org/datasets/ds004100>`__
     - No
     - —
   * - :doc:`ISRUC-Sleep <datasets/pyhealth.datasets.ISRUCDataset>`
     - Open
     - `ISRUC <https://sleeptight.isr.uc.pt/>`__
     - No
     - —
   * - :doc:`EESM23 (ear-EEG) <datasets/pyhealth.datasets.EESM23Dataset>`
     - Open
     - `OpenNeuro <https://openneuro.org/datasets/ds005178>`__
     - No
     - —
   * - :doc:`AHEPA Dementia EEG <datasets/pyhealth.datasets.AHEPADementiaDataset>`
     - Open
     - `OpenNeuro <https://openneuro.org/datasets/ds004504>`__
     - No
     - —
   * - :doc:`PAD-UFES-20 <datasets/pyhealth.datasets.PADUFES20Dataset>`
     - Open (CC BY 4.0)
     - `Mendeley Data <https://data.mendeley.com/datasets/zr7vgbcyr2/1>`__
     - No
     - —
   * - :doc:`NIH ChestX-ray14 <datasets/pyhealth.datasets.ChestXray14Dataset>`
     - Open
     - `NIH <https://nihcc.app.box.com/v/ChestXray-NIHCC>`__
     - Yes
     - —
   * - :doc:`Jichi DR fundus <datasets/pyhealth.datasets.JichiDRDataset>`
     - Open
     - `figshare <https://figshare.com/articles/dataset/4879853>`__
     - No
     - —
   * - :doc:`Medical Segmentation Decathlon <datasets/pyhealth.datasets.MSDSegmentationDataset>`
     - Open
     - `MSD <http://medicaldecathlon.com/>`__
     - Yes
     - —
   * - :doc:`BCSS (breast pathology) <datasets/pyhealth.datasets.BCSSDataset>`
     - Open
     - `GitHub <https://github.com/PathologyDataScience/BCSS>`__
     - No
     - —
   * - :doc:`BMD-HS <datasets/pyhealth.datasets.BMDHSDataset>`
     - Open
     - `GitHub <https://github.com/sani002/BMD-HS-Dataset>`__
     - No
     - —
   * - :doc:`HAM10000 (ISIC 2018 Task 3) <datasets/pyhealth.datasets.HAM10000Dataset>`
     - Open (CC BY-NC 4.0)
     - `ISIC <https://challenge.isic-archive.com/data/#2018>`__
     - Yes
     - —
   * - :doc:`FARFUM-RoP (retinopathy of prematurity) <datasets/pyhealth.datasets.FARFUMROPDataset>`
     - Open (research and education)
     - `Figshare <https://doi.org/10.6084/m9.figshare.c.6721269.v2>`__
     - No
     - —
   * - :doc:`Ostrava infant retina (ROP) <datasets/pyhealth.datasets.TimkovicROPDataset>`
     - Open (CC0)
     - `Figshare <https://doi.org/10.6084/m9.figshare.24565681.v1>`__
     - No
     - —
   * - :doc:`PH2 <datasets/pyhealth.datasets.PH2Dataset>`
     - Restricted / request (form)
     - `PH2 <https://www.fc.up.pt/addi/ph2%20database.html>`__
     - No
     - —
   * - :doc:`Polyp detection (PraNet benchmark) <datasets/pyhealth.datasets.PolypDataset>`
     - Open (research use)
     - `PraNet <https://github.com/DengPingFan/PraNet>`__
     - No
     - —
   * - :doc:`SUPPORT2 <datasets/pyhealth.datasets.Support2Dataset>`
     - Open
     - `UCI <https://archive.ics.uci.edu/dataset/880/support2>`__
     - No
     - —
   * - :doc:`LNDb (lung nodule CT) <datasets/pyhealth.datasets.LNDbDataset>`
     - Open, no account (CC BY 4.0 or CC BY-NC-ND 4.0; the record states both)
     - `Zenodo <https://doi.org/10.5281/zenodo.8348419>`__
     - No (RAR archives)
     - One ``dataN.rar`` (~40 CTs) is enough
   * - :doc:`METABRIC <datasets/pyhealth.datasets.MetabricDataset>`
     - Open
     - `GitHub <https://github.com/XintianHan/Survival-MDN>`__
     - Yes
     - —
   * - :doc:`KiTS23 (kidney tumour CT) <datasets/pyhealth.datasets.KiTS23Dataset>`
     - Open, no account (CC BY-NC-SA 4.0)
     - `GitHub <https://github.com/neheller/kits23>`__ + `Hugging Face <https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging>`__
     - No (``kits23_download_data``)
     - Single CTs by URL (``wget``)
   * - :doc:`Rotterdam <datasets/pyhealth.datasets.RotterdamDataset>`
     - Open
     - `R survival <https://stat.ethz.ch/R-manual/R-devel/library/survival/html/rotterdam.html>`__
     - No
     - —
   * - :doc:`TCGA-PRAD <datasets/pyhealth.datasets.TCGAPRADDataset>`
     - Open
     - `GDC <https://portal.gdc.cancer.gov/projects/TCGA-PRAD>`__
     - No
     - —
   * - :doc:`Brain Tumor MRI (Bhuvaji) <datasets/pyhealth.datasets.BrainTumorMRIDataset>`
     - Open (MIT, per the Kaggle listing)
     - `GitHub <https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet>`__, `Kaggle <https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri>`__
     - No (``git clone`` or ``kaggle datasets download``)
     - —
   * - :doc:`ClinVar <datasets/pyhealth.datasets.ClinVarDataset>`
     - Open
     - `NCBI <https://ftp.ncbi.nlm.nih.gov/pub/clinvar/>`__
     - No
     - —
   * - :doc:`CBIS-DDSM <datasets/pyhealth.datasets.CBISDDSMDataset>`
     - Open
     - `TCIA <https://www.cancerimagingarchive.net/collection/cbis-ddsm/>`__
     - CSVs only; DICOMs (163.5 GB) via the NBIA Data Retriever, or a few series with ``download_series()``
     - —
   * - :doc:`Synthea <datasets/pyhealth.datasets.SyntheaCSVDataset>`
     - Open (synthetic)
     - `Synthea <https://synthea.mitre.org/downloads>`__
     - Generate locally
     - —
   * - :doc:`UK Biobank (diagnoses and lifestyle) <datasets/pyhealth.datasets.UKBiobankDataset>`
     - Approved application, access fee
     - `UK Biobank <https://www.ukbiobank.ac.uk/use-our-data/apply-for-access/>`__
     - No (Table Exporter on the Research Analysis Platform)
     - —
   * - :doc:`CMMD <datasets/pyhealth.datasets.CMMDDataset>`
     - Open
     - `TCIA <https://www.cancerimagingarchive.net/collection/cmmd/>`__
     - No (22.86 GB via the NBIA Data Retriever; clinical sheet by ``wget``)
     - —
   * - :doc:`OMOP CDM (format) <datasets/pyhealth.datasets.OMOPDataset>`
     - Depends on source
     - `OHDSI <https://www.ohdsi.org/data-standardization/>`__
     - —
     - `MIMIC-IV demo in OMOP <https://physionet.org/content/mimic-iv-demo-omop/0.9/>`__
   * - :doc:`ABIDE I (PCP connectivity) <datasets/pyhealth.datasets.ABIDEDataset>`
     - Open, no account (CC BY-NC-SA 3.0)
     - `PCP / S3 <http://preprocessed-connectomes-project.org/abide/download.html>`__
     - Yes
     - ``max_subjects`` partial download
   * - :doc:`MEDS (format) <datasets/pyhealth.datasets.MEDSDataset>`
     - Depends on source
     - `MEDS <https://medical-event-data-standard.github.io/>`__
     - —
     - EHRSHOT ships a MEDS release
   * - :doc:`COVID-BLUES (lung ultrasound) <datasets/pyhealth.datasets.COVIDBLUESDataset>`
     - Open, no account (CC BY-NC-ND 4.0)
     - `GitHub <https://github.com/NinaWie/COVID-BLUES>`__
     - No (``git clone``)
     - —
   * - :doc:`CDC COVID-19 Case Surveillance <datasets/pyhealth.datasets.CDCCOVIDDataset>`
     - Open public-use data
     - `CDC Socrata <https://data.cdc.gov/d/n8mc-b4w4>`__
     - CSV export
     - Bounded API samples supported
   * - :doc:`FHIR (format) <datasets/pyhealth.datasets.FHIRDataset>`
     - Depends on source
     - `HL7 <https://www.hl7.org/fhir/>`__
     - —
     - `MIMIC-IV FHIR demo <https://physionet.org/content/mimic-iv-fhir-demo/2.1.0/>`__

Available Datasets
------------------

.. toctree::
    :maxdepth: 3

    datasets/pyhealth.datasets.BaseDataset
    datasets/pyhealth.datasets.RetinaMNISTDataset
    datasets/pyhealth.datasets.CDCCOVIDDataset
    datasets/pyhealth.datasets.PBCDataset
    datasets/pyhealth.datasets.SampleDataset
    datasets/pyhealth.datasets.PatchDataset
    MSD Base Loader <datasets/pyhealth.datasets.MSDSegmentationDataset>
    datasets/pyhealth.datasets.MSDHippocampusDataset
    datasets/pyhealth.datasets.MSDProstateDataset
    datasets/pyhealth.datasets.MSDSpleenDataset
    datasets/pyhealth.datasets.MSDBrainTumourDataset
    datasets/pyhealth.datasets.MSDHeartDataset
    datasets/pyhealth.datasets.MSDLiverDataset
    datasets/pyhealth.datasets.MSDLungDataset
    datasets/pyhealth.datasets.MSDPancreasDataset
    datasets/pyhealth.datasets.CHAOSDataset
    datasets/pyhealth.datasets.ACDCDataset
    datasets/pyhealth.datasets.RSNAPneumoniaDataset
    datasets/pyhealth.datasets.PADUFES20Dataset
    datasets/pyhealth.datasets.ISIC2020Dataset
    datasets/pyhealth.datasets.MGUS2Dataset
    datasets/pyhealth.datasets.PBCRDataset
    datasets/pyhealth.datasets.NWTCODataset
    datasets/pyhealth.datasets.FLChainDataset
    datasets/pyhealth.datasets.CBISDDSMDataset
    datasets/pyhealth.datasets.MIMIC3Dataset
    datasets/pyhealth.datasets.JichiDRDataset
    datasets/pyhealth.datasets.MIMIC4Dataset
    datasets/pyhealth.datasets.LNDbDataset
    datasets/pyhealth.datasets.MIMIC4EHRDataset
    datasets/pyhealth.datasets.CMMDDataset
    datasets/pyhealth.datasets.MIMIC4NoteDataset
    datasets/pyhealth.datasets.BCSSDataset
    datasets/pyhealth.datasets.MIMIC4CXRDataset
    datasets/pyhealth.datasets.ABIDEDataset
    datasets/pyhealth.datasets.PooledDataset
    datasets/pyhealth.datasets.MIMIC4EDDataset
    datasets/pyhealth.datasets.KiTS23Dataset
    datasets/pyhealth.datasets.MIMIC4ImaGenomeDataset
    datasets/pyhealth.datasets.MedModMIMIC4Dataset
    datasets/pyhealth.datasets.BrainTumorMRIDataset
    datasets/pyhealth.datasets.FHIRDataset
    datasets/pyhealth.datasets.MEDSDataset
    datasets/pyhealth.datasets.MIMIC4FHIR
    datasets/pyhealth.datasets.MedicalTranscriptionsDataset
    datasets/pyhealth.datasets.MedLingoDataset
    datasets/pyhealth.datasets.MedNLIDataset
    datasets/pyhealth.datasets.CardiologyDataset
    datasets/pyhealth.datasets.HIRIDDataset
    datasets/pyhealth.datasets.ChapmanShaoxingDataset
    datasets/pyhealth.datasets.eICUDataset
    datasets/pyhealth.datasets.SEERDataset
    datasets/pyhealth.datasets.ISRUCDataset
    datasets/pyhealth.datasets.HMCDataset
    datasets/pyhealth.datasets.HBNEEGDataset
    datasets/pyhealth.datasets.HUPiEEGDataset
    datasets/pyhealth.datasets.MIMICExtractDataset
    datasets/pyhealth.datasets.OMOPDataset
    datasets/pyhealth.datasets.SyntheaCSVDataset
    datasets/pyhealth.datasets.UKBiobankDataset
    datasets/pyhealth.datasets.DREAMTDataset
    datasets/pyhealth.datasets.PMDataDataset
    datasets/pyhealth.datasets.SHHSDataset
    datasets/pyhealth.datasets.NCHSleepDataset
    datasets/pyhealth.datasets.CHATDataset
    datasets/pyhealth.datasets.SleepEDFDataset
    datasets/pyhealth.datasets.NSRRSleepDataset
    datasets/pyhealth.datasets.WESADDataset
    datasets/pyhealth.datasets.EHRShotDataset
    datasets/pyhealth.datasets.Support2Dataset
    datasets/pyhealth.datasets.TADPOLEDataset
    datasets/pyhealth.datasets.MetabricDataset
    datasets/pyhealth.datasets.GBSGDataset
    datasets/pyhealth.datasets.RotterdamDataset
    datasets/pyhealth.datasets.BMDHSDataset
    datasets/pyhealth.datasets.COVID19CXRDataset
    datasets/pyhealth.datasets.ISIC2019Dataset
    datasets/pyhealth.datasets.ChestXray14Dataset
    datasets/pyhealth.datasets.COVIDBLUESDataset
    datasets/pyhealth.datasets.TMED2Dataset
    datasets/pyhealth.datasets.ChestImaGenomeDataset
    datasets/pyhealth.datasets.HAM10000Dataset
    datasets/pyhealth.datasets.FARFUMROPDataset
    datasets/pyhealth.datasets.TimkovicROPDataset
    datasets/pyhealth.datasets.PH2Dataset
    datasets/pyhealth.datasets.PolypDataset
    datasets/pyhealth.datasets.PhysioNetDeIDDataset
    datasets/pyhealth.datasets.EEGBCIDataset
    datasets/pyhealth.datasets.AHEPADementiaDataset
    datasets/pyhealth.datasets.BCICompetitionIV2aDataset
    MIT-BIH Arrhythmia Dataset <datasets/pyhealth.datasets.MITBIHDataset>
    PTB-XL Dataset <datasets/pyhealth.datasets.PTBXLDataset>
    PhysioNet 2012 Dataset <datasets/pyhealth.datasets.PhysioNet2012Dataset>
    PhysioNet 2019 Dataset <datasets/pyhealth.datasets.PhysioNet2019Dataset>
    datasets/pyhealth.datasets.TUABDataset
    datasets/pyhealth.datasets.TUEVDataset
    datasets/pyhealth.datasets.CHBMITDataset
    datasets/pyhealth.datasets.HelsinkiNeonatalDataset
    datasets/pyhealth.datasets.EESM23Dataset
    datasets/pyhealth.datasets.NHANESDataset
    datasets/pyhealth.datasets.IIICDataset
    datasets/pyhealth.datasets.ClinVarDataset
    datasets/pyhealth.datasets.COSMICDataset
    datasets/pyhealth.datasets.GWASProxySimDataset
    datasets/pyhealth.datasets.RiskProgressionSimDataset
    datasets/pyhealth.datasets.TCGAPRADDataset
    datasets/pyhealth.datasets.VSACDataset
    datasets/pyhealth.datasets.CCEPECoGDataset
    datasets/pyhealth.datasets.splitter
    datasets/pyhealth.datasets.hf_splitter
    datasets/pyhealth.datasets.GoldTestSplit
    datasets/pyhealth.datasets.utils
    datasets/pyhealth.datasets.TCGARNASeqDataset
    datasets/pyhealth.datasets.RegensburgPediatricAppendicitisDataset
