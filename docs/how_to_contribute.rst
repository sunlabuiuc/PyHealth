.. _how_to_contribute:

=====================
How to Contribute
=====================

We welcome contributions to PyHealth! This guide will help you get started with contributing datasets, tasks, models, bug fixes, or other improvements to the project.

.. card:: 🌐 Read the Contributor Quick Guide on pyhealth.dev
   :link: https://pyhealth.dev/how_to_contribute.html
   :link-type: url
   :class-card: sd-bg-primary sd-text-white sd-text-center

   **pyhealth.dev** — what makes a good pull request, and how to get it reviewed →

Examples of Great Contributions
================================

Before diving into the details, here are some excellent pull requests that demonstrate what we're looking for. Use these as references when creating your own contributions:

**Dataset & Task Contributions:**

- **ChestX-ray14 Dataset with Classification Tasks** (`PR #392 <https://github.com/sunlabuiuc/PyHealth/pull/392/files>`_)
  
  This is an exemplary dataset contribution that includes:
  
  - Complete dataset implementation with proper documentation
  - Both binary and multilabel classification tasks
  - Comprehensive test cases with synthetic data
  - API documentation files
  - Example notebooks demonstrating usage
  - Clear PR description with file guide

**Model Updates & Revamps:**

- **Model Compatibility Updates** (`PR #610 <https://github.com/sunlabuiuc/PyHealth/pull/610>`_)
  
  A great example of updating models to work with PyHealth 2.0:
  
  - Systematic updates across multiple models
  - Maintained backward compatibility where possible
  - Clear documentation of breaking changes
  - Updated examples and test cases

These contributions demonstrate the level of completeness and documentation we appreciate. Take some time to review them to understand our expectations!

Review Criteria
===============

All contributions to PyHealth are evaluated based on the following criteria:

1. **Completeness**

   Your contribution should be production-ready and complete. This includes:
   
   - Comprehensive test cases with synthetic data
   - Complete API documentation following our style guide
   - Proper inheritance from base classes with all required methods implemented
   - Working examples demonstrating usage
   - Clear docstrings for all public methods and classes

2. **Relevance to Healthcare**

   PyHealth is a healthcare-focused library. Contributions should address healthcare-specific problems or datasets. Being sourced from or inspired by a peer-reviewed publication strengthens your contribution and provides validation of the approach.

3. **Relevance to the Package**

   Your contribution should enhance PyHealth's utility for the broader community. Consider:
   
   - Does this add meaningful functionality that others will use?
   - Does it integrate well with existing PyHealth components?
   - Does it follow established patterns and conventions?
   - Will it create confusion or maintenance burden?
   
   The goal is to grow PyHealth thoughtfully, not just add features for the sake of features.

Getting Started
===============

Prerequisites
-------------

PyHealth uses GitHub for development, so you'll need a GitHub account to contribute.

Setting Up Your Development Environment
---------------------------------------

To start contributing to PyHealth:

1. **Fork the PyHealth repository** on GitHub
2. **Clone your forked repository** to your local machine:

   .. code-block:: bash

      git clone https://github.com/your_username/PyHealth.git
      cd PyHealth

3. **Install dependencies**:

   .. code-block:: bash

      pip install -e . 

4. **Implement your code** with proper test cases
5. **Push changes** to your forked repository
6. **Create a pull request** to the main PyHealth repository

   - Target the ``master`` branch
   - Enable edits by maintainers
   - Rebase with the remote ``sunlabuiuc`` master branch before creating the PR

Data Access for Testing
========================

If you're new to working with healthcare datasets and need access to data for testing your contributions, here are some helpful resources:

Getting MIMIC Access
--------------------

For full access to MIMIC datasets, you'll need to complete credentialing through PhysioNet. Detailed instructions are available in our `Getting MIMIC Access Guide <https://docs.google.com/document/d/1NHgXzSPINafSg8Cd_whdfSauFXgh-ZflZIw5lu6k2T0/edit?usp=sharing>`_.

Using Demo Datasets
-------------------

While completing the credentialing process, you can use publicly available demo datasets to develop and test your code:

- **MIMIC-IV Demo**: A subset of 100 patients from MIMIC-IV, available at https://physionet.org/content/mimic-iv-demo/2.2/
- **MIMIC-III Demo**: A subset of 100 patients from MIMIC-III, available at https://physionet.org/content/mimiciii-demo/1.4/

These demo datasets are open access and do not require credentialing. They're perfect for:

- Testing your dataset implementations
- Developing new tasks
- Creating reproducible examples
- Verifying your code works before requesting full data access

**Important Note on Test Data**: While demo datasets are useful for development, your test cases should use **small synthetic/pseudo data** to ensure fast execution in continuous integration. Demo datasets (even with 100 patients) are too large for unit tests. See the "Writing Fast and Performant Tests" section below for guidance on creating minimal test fixtures.

Examples and Tutorials
----------------------

Before implementing new features, review our tutorials page for examples. The tutorials include Jupyter notebooks demonstrating:

- How to load and process datasets
- How to define and run tasks
- How to train and evaluate models
- Best practices for working with PyHealth

Visit the :ref:`tutorials` page in our documentation to explore these examples.

Implementation Requirements
===========================

Code File Headers
-----------------

For new contributors, include the following information at the top of your code files:

- Your name(s)
- Your NetID(s) (if applicable for UIUC students)
- Paper title (if applicable to a reproducibility contribution)
- Paper link (if applicable)
- Description of the task/dataset/model you're implementing

Code Style and Documentation
-----------------------------

**General Guidelines:**

- Use object-oriented programming with well-defined and typed functions
- Follow snake_case naming for variables and functions (e.g., ``this_variable``)
- Use PascalCase for class names (e.g., ``ThisClass``)
- Follow PEP8 style with 88 character line length
- Use Google style for docstrings

**Function Documentation Requirements:**

Each function must document:

- **Input arguments**: Define variable types and descriptions
- **Output arguments**: Define variable types and descriptions  
- **High-level description** of what the function does
- **Example use case** or where it will be called

**Example Well-Documented Function:**

.. code-block:: python

   def parse_basic_info(self, patients: Dict[str, Patient]) -> Dict[str, Patient]:
       """Helper functions which parses patients and admissions tables.

       Will be called in `self.parse_tables()`

       Docs:
           - patients: https://mimic.mit.edu/docs/iv/modules/hosp/patients/
           - admissions: https://mimic.mit.edu/docs/iv/modules/hosp/admissions/

       Args:
           patients: a dict of `Patient` objects indexed by patient_id.

       Returns:
           The updated patients dict.
       """

Which Tests CI Runs
-------------------

On a pull request, CI runs only the tests your change can affect, not the
whole suite. ``tools/select_tests.py`` follows imports from each changed file
to the test modules that use it. A new model with its own test usually runs a
handful of modules. A change under ``docs/`` or ``examples/`` runs only the
tests that import the changed example or name the file, usually none. The
test job's summary lists
each selected test and the import chain that selected it.

- **Run the same selection locally**: ``make testaffected`` runs the tests
  affected by your branch relative to ``origin/master``, including
  uncommitted changes. ``python tools/select_tests.py --base origin/master``
  only lists them.
- **Tests must import what they test.** Selection also follows full dotted
  names in strings (``"pyhealth.models.RNN"``, ``mock.patch`` targets), code a
  test runs with ``python -c``, files loaded by path, and helpers imported
  from the test's own folder. A test that reaches your code only through a
  short name (a registry key, ``getattr`` with a computed name) or a data file
  it doesn't name can be skipped, so import the class you test.
- **Untested code is still checked.** Whenever a PR changes code under
  ``pyhealth/``, CI compiles the package and imports each changed module,
  even if no test is selected.
- **Everything runs** when you change build or CI configuration
  (``pyproject.toml``, ``pixi.lock``, the workflow), ``tests/base.py`` or a
  ``conftest.py``, or anything ``import pyhealth`` loads. A maintainer can
  also add the ``full-ci`` label and re-run the job.
- **Coverage stays whole-repository.** The PR's coverage is merged with the
  last full run on ``master``, so the reported total and each changed file's
  coverage match what a full run would show. The one exception: if your
  change stops tests reaching lines in a file you didn't change, the total
  still counts them until the next full run on ``master``. Master, a weekly
  schedule and manual runs always run every test.

Types of Contributions
======================

Contributing a Dataset
----------------------

All datasets must follow these guidelines:

- **Inherit from BaseDataset**: All datasets must inherit from the appropriate BaseDataset class
- **Follow established patterns**: 
  
  - For EHR datasets: See the `MIMIC4 dataset example <https://github.com/sunlabuiuc/PyHealth/blob/master/pyhealth/datasets/mimic4.py>`_
  - For image datasets: See the `COVID-19 CXR dataset example <https://github.com/sunlabuiuc/PyHealth/blob/master/pyhealth/datasets/covid19_cxr.py>`_ where each folder represents a sample

- **Include a test task**: Datasets should ideally have an associated task for testing purposes

**Key Requirements:**

- Define all required variables outlined in the BaseDataset documentation
- Provide clear data loading and processing methods
- Include proper error handling and validation

Contributing a Task
-------------------

Tasks must follow the established task class structure:

- **Inherit from base task class**: Follow the pattern defined in existing tasks
- **Examples to reference**:
  
  - `Mortality prediction task <https://github.com/sunlabuiuc/PyHealth/blob/master/pyhealth/tasks/mortality_prediction.py>`_
  - `COVID-19 X-ray classification task <https://github.com/sunlabuiuc/PyHealth/blob/master/pyhealth/tasks/covid19_cxr_classification.py>`_

- **Flexibility**: Tasks can include various implementation details but must have clear inputs/outputs
- **Test cases**: Include example test cases with defined inputs and expected outputs

Contributing a Model
--------------------

Models must follow the model base class structure:

- **Inherit from BaseModel**: All models must inherit from the appropriate base model class
- **Reference implementation**: See the `RNN model example <https://github.com/sunlabuiuc/PyHealth/blob/master/pyhealth/models/rnn.py>`_
- **Test cases**: Include example test cases with dummy inputs and expected outputs

**Key Requirements:**

- Implement required abstract methods from the base class
- Provide clear forward pass implementation
- Include proper initialization and configuration methods

Required File Updates
=====================

When contributing new features to PyHealth, you'll need to create and update several files to ensure your contribution is properly integrated into the library. Below are detailed examples of what files should be included for different types of contributions.

Contributing a New Dataset: Complete File Checklist
----------------------------------------------------

When adding a new dataset (e.g., ``NewDataset``), you should create and update the following files:

**1. Core Implementation File**

``pyhealth/datasets/new_dataset.py``

- Inherits from appropriate BaseDataset class
- Implements all required data loading and parsing methods
- Includes comprehensive docstrings following Google style
- Cites the dataset: the class docstring links to the dataset's source site
  (for example its PhysioNet, Kaggle or project page) or to the paper that
  introduced it. The AI review asks for this link on every new dataset.
- Contains proper type hints for all methods

**2. Documentation File**

``docs/api/datasets/pyhealth.datasets.new_dataset.rst``

Create a new reStructuredText file documenting your dataset:

.. code-block:: rst

   pyhealth.datasets.new_dataset
   =============================

   Overview
   --------

   Brief description of the dataset and its key characteristics: what the
   data is, how to get access to it, and what folder and files ``root``
   should contain. Keep it short.

   Source: `Dataset name <https://link-to-the-dataset-or-paper>`_

   API Reference
   -------------

   .. autoclass:: pyhealth.datasets.NewDataset
       :members:
       :undoc-members:
       :show-inheritance:

**3. Update Dataset Index**

``docs/api/datasets.rst``

Add your new dataset to the table of contents:

.. code-block:: rst

   .. toctree::
       :maxdepth: 4

       datasets/pyhealth.datasets.existing_dataset1
       datasets/pyhealth.datasets.existing_dataset2
       datasets/pyhealth.datasets.new_dataset
       ...

**4. Test Case File**

``tests/core/test_new_dataset.py``

Create comprehensive test cases that verify:

- Dataset can be instantiated correctly
- Data loading works with demo/synthetic data
- All parsing methods execute without errors
- Output formats match expected schemas
- Edge cases are handled appropriately

**Critical: Use Synthetic/Pseudo Data for Tests**

Your test cases must use **small, synthetic data** rather than real datasets. Create minimal CSV files or in-memory data structures with just enough records to verify functionality:

- Use 2-5 patients maximum (not 100!)
- Create a few events per patient (5-10 records total)
- Generate this data programmatically or as tiny fixture files in ``test-resources/``
- Ensure tests complete in milliseconds, not seconds

Example test structure with synthetic data:

.. code-block:: python

   import unittest
   import tempfile
   import pandas as pd
   from pathlib import Path
   from pyhealth.datasets import NewDataset

   class TestNewDataset(unittest.TestCase):
       def setUp(self):
           # Create temporary directory with synthetic data
           self.test_dir = tempfile.mkdtemp()
           
           # Create minimal synthetic patient data
           patients_df = pd.DataFrame({
               'patient_id': [1, 2, 3],
               'birth_date': ['1980-01-01', '1975-05-15', '1990-03-20'],
               'gender': ['M', 'F', 'M']
           })
           patients_df.to_csv(Path(self.test_dir) / 'patients.csv', index=False)
           
           # Create minimal synthetic events
           events_df = pd.DataFrame({
               'patient_id': [1, 1, 2, 3],
               'event_time': ['2020-01-01', '2020-01-05', '2020-02-01', '2020-03-01'],
               'event_code': ['D001', 'P002', 'D003', 'D001']
           })
           events_df.to_csv(Path(self.test_dir) / 'events.csv', index=False)
           
           # Instantiate dataset with synthetic data
           self.dataset = NewDataset(root=self.test_dir)
       
       def test_load_data(self):
           # Test that data loads correctly
           self.assertEqual(len(self.dataset.patients), 3)
       
       def test_parse_tables(self):
           # Test that parsing produces expected format
           patient = self.dataset.patients[1]
           self.assertIsNotNone(patient)
           self.assertTrue(hasattr(patient, 'visits'))

**5. Associated Task (Optional but Recommended)**

``pyhealth/tasks/new_dataset_task.py``

If your dataset enables a specific machine learning task, create a task file that:

- Defines the task's objective (e.g., mortality prediction, disease classification)
- Specifies input features and label generation
- Implements data preprocessing specific to the task
- Includes example usage in docstrings

**What Should Be Tested:**

For each new dataset contribution, your test cases should verify:

- **Data Loading**: The dataset can locate and load files from the specified directory
- **Patient Parsing**: Patient-level information is correctly extracted and structured
- **Event Parsing**: Clinical events (diagnoses, procedures, medications, etc.) are properly parsed
- **Data Integrity**: No missing critical fields, appropriate data types, valid value ranges
- **Sample Output**: At least one complete example showing input data → processed output
- **Performance**: Tests run quickly (**critical**: always use tiny synthetic data, never real datasets)

**Why Synthetic Data Matters:**

- **Speed**: CI/CD pipelines must complete quickly; tests with real data can take minutes or hours
- **Reproducibility**: Synthetic data ensures tests work without credentials or external dependencies
- **Maintainability**: Small fixtures are easy to understand, modify, and debug
- **Coverage**: You can create edge cases and corner cases easily with synthetic data

Contributing a New Task: File Checklist
----------------------------------------

**Files Required:**

1. ``pyhealth/tasks/new_task.py`` - Core task implementation
2. ``docs/api/tasks/pyhealth.tasks.new_task.rst`` - Documentation file
3. ``docs/api/tasks.rst`` - Update the task index
4. ``tests/core/test_new_task.py`` - Test cases with synthetic data
5. Example usage in ``examples/`` directory (optional but encouraged; required
   for a bounty, see :ref:`bounty-pull-requests`)

**Task Test Requirements:**

Task tests should verify:

- Task can process synthetic dataset samples correctly
- Label generation works as expected
- Feature extraction produces correct output format
- Edge cases (missing data, empty visits) are handled gracefully

Use synthetic ``Patient`` objects or minimal datasets (2-5 patients) to test task logic quickly.

Contributing a New Model: File Checklist
-----------------------------------------

**Files Required:**

1. ``pyhealth/models/new_model.py`` - Core model implementation
2. ``docs/api/models/pyhealth.models.new_model.rst`` - Documentation file
3. ``docs/api/models.rst`` - Update the model index
4. ``tests/core/test_new_model.py`` - Test cases with dummy data
5. Example usage in ``examples/`` directory (optional but encouraged; required
   for a bounty, see :ref:`bounty-pull-requests`)

**Model Test Requirements:**

Model tests should verify:

- Model can be instantiated with various configurations
- Forward pass executes correctly with dummy inputs
- Output shapes match expected dimensions
- Gradient computation works (for trainable models)
- Model can save and load state correctly

**Use minimal synthetic tensors for model tests:**

.. code-block:: python

   import torch
   import unittest
   from pyhealth.models import NewModel

   class TestNewModel(unittest.TestCase):
       def test_forward_pass(self):
           # Use tiny dimensions for fast testing
           model = NewModel(
               input_dim=10,
               hidden_dim=8,  # Keep small!
               output_dim=2
           )
           
           # Create minimal synthetic input (batch_size=2)
           x = torch.randn(2, 10)
           
           # Test forward pass
           output = model(x)
           self.assertEqual(output.shape, (2, 2))

General Documentation Guidelines
---------------------------------

For all contributions:

- **Keep documentation consistent** with existing files in the same category
- **Include working examples** in docstrings whenever possible
- **Reference related classes/methods** using Sphinx cross-references
- **Update index files** so your contribution appears in the documentation
- **Use small, reproducible examples** in your documentation that others can easily run

Test Case Requirements
======================

Every contribution must include two types of test cases:

1. **Automated tests**: These will be run by our continuous integration system
2. **Manual test cases**: You must define these yourself with:

   - Clear input specifications
   - Expected output formats
   - Example usage demonstrating functionality

**Note**: You can use frontier LLMs to help generate basic test cases, which we consider valid as long as they are reasonable and comprehensive.

All unit tests should be placed in the `tests/` directory following the existing structure, with 'tests/core/' for core functionality tests.

Writing Fast and Performant Tests
---------------------------------

**Test cases must run quickly in CI/CD.** Follow these guidelines to ensure your tests are fast and efficient:

**Creating Synthetic/Pseudo Data:**

The most important rule: **never use real datasets in test cases.** Instead, create minimal synthetic data:

1. **Generate data programmatically**: Use pandas, numpy, or Python dictionaries to create tiny datasets in-memory
2. **Use fixture files**: Place small synthetic CSV/JSON files in ``test-resources/`` (max a few KB each)
3. **Keep it minimal**: 2-5 patients, 5-20 events total - just enough to test logic
4. **Use temporary directories**: Create data in ``tempfile.mkdtemp()`` and clean up after tests

**Example of creating synthetic data in a test:**

.. code-block:: python

   import tempfile
   import pandas as pd
   from pathlib import Path

   def setUp(self):
       # Create temporary directory
       self.test_dir = tempfile.mkdtemp()
       
       # Generate minimal synthetic CSV files
       pd.DataFrame({
           'id': [1, 2, 3],
           'value': ['A', 'B', 'C']
       }).to_csv(Path(self.test_dir) / 'data.csv', index=False)
       
       # Now use self.test_dir as your dataset root

**Additional Performance Guidelines:**

- **Keep tests fast**: Each test should complete in milliseconds; entire suite in seconds
- **Place core unit tests** in ``tests/core/`` and name files ``test_*.py``
- **Avoid network access**: No external APIs, downloads, or database connections
- **Use small configurations**: Minimal sample sizes, tiny models (e.g., ``hidden_dim=4``), ``batch_size=2``, ``epochs=1``
- **Make tests deterministic**: Set random seeds (``np.random.seed(42)``, ``torch.manual_seed(42)``)
- **Mock heavy operations**: Stub or monkeypatch I/O, model training, or expensive computations when testing logic
- **Skip heavyweight tests**: Use pytest markers for any tests that can't be made fast; default tests must run quickly

**What NOT to do in tests:**

- ❌ Load MIMIC-III/IV demo datasets (too large)
- ❌ Download data from the internet
- ❌ Train models for multiple epochs
- ❌ Use real medical images or large files
- ❌ Require credentials or external databases
- ❌ Run tests that take > 1 second each

Pull Request Guidelines
=======================

Formatting Your Pull Request
----------------------------

Every pull request must include the following information in the comment:

1. **Who you are** (include NetID if you're an Illinois student)
2. **Type of contribution** (dataset, task, model, bug fix, etc.)
3. **High-level description** of what you've implemented
4. **File guide**: Quick rundown of which files to examine to test your implementation

**Example PR Description:**

.. code-block:: text

   **Contributor:** Jane Doe (jdoe2@illinois.edu)
   
   **Contribution Type:** New Dataset
   
   **Description:** Added support for the XYZ Hospital dataset with patient 
   admission records and diagnostic codes. Includes data preprocessing and 
   sample task for mortality prediction.
   
   **Files to Review:**
   - `pyhealth/datasets/xyz_hospital.py` - Main dataset implementation
   - `pyhealth/tasks/xyz_mortality.py` - Example task
   - `tests/core/test_xyz_dataset.py` - Test cases

.. _bounty-pull-requests:

Bounty Pull Requests
--------------------

A bounty in `bounty.yaml <https://github.com/sunlabuiuc/PyHealth/blob/master/bounty.yaml>`_
asks for a published method to be reproduced in PyHealth. People will use
your code as that paper's method, so bounty pull requests are held to a
stricter bar than other contributions, and every claim must be traceable to
the paper. Put the bounty's ID in the title, like ``[BTY-50] Add UDC``.

**Required before the pull request can be approved:**

- **Citation.** The paper's title and link (arXiv, DOI or an open PDF), and
  the official code's link if there is one, in the module header and in the
  class docstring or its ``docs/api/`` page. It must be the paper the bounty
  names: if ``bounty.yaml`` links a paper, link the same one. If that link is
  wrong, ask a maintainer to correct ``bounty.yaml``.
- **A description of the method.** The class docstring or ``docs/api/`` page
  must explain the paper's method in your own words: its key components
  (modules, layers, losses, training stages such as pretraining, and how
  inputs and labels are formed), and which class or function implements
  each. Naming the paper, or saying the code is "based on" it, is not enough.
  The review checks the code against this description: a component you
  describe but don't implement is treated as a serious problem. The review
  also reads the paper itself and checks the code against its method section,
  so a key component left out or replaced by something generic is caught even
  if your description omits it.
- **The bounty's scope, accounted for.** Every method, task, dataset and
  procedure the bounty names is either delivered or listed as not delivered.
- **An example script** in ``examples/`` that runs the method end to end
  (dataset, task, model, ``Trainer`` and the paper's metrics) on a dataset
  the bounty names.
- **Deviations from the paper, listed**: anything that differs from the paper
  or its official code and could change results, such as the architecture,
  loss, labels, cohort, preprocessing or hyperparameters, with the reason.
- **No data leakage**: no inputs from after the prediction time, each patient
  in only one split, and anything fitted (vocabularies, graphs, normalization)
  fitted on the training data only.

**The pull request's description must have a Bounty section** in this form.
The PR Contribution Rules check fails without it, and checks that the paper
matches ``bounty.yaml`` and that the files you name exist and cite the paper:

.. code-block:: markdown

   ## Bounty
   - **Paper:** <title>, <link>
   - **arXiv version:** <arxiv.org link> (optional; see below)
   - **Official code:** <link, or "none">
   - **Method described in:** <docs/api/... page or pyhealth/... module>
   - **Delivered:**
     - <each item the bounty names>: <files>
   - **Not delivered:**
     - <each item left out>, or "none"
   - **Deviations from the paper:**
     - <what differs and why>, or "none"

**The paper's text comes from arXiv.** The review reads the paper from its
arXiv HTML page: the ``[paper]`` link in ``bounty.yaml`` if it is on arXiv,
otherwise its ``[arxiv]`` link. If the paper was published elsewhere (AAAI,
Nature and so on) and ``bounty.yaml`` lists no arXiv version, give one as
``arXiv version:`` in the Bounty section; the review checks that its title
matches the published paper's, which it looks up from the DOI in the
``[paper]`` link (or a Nature article link). The review then reads that
version, and a maintainer reviews the pull request and confirms it is the
paper. If no arXiv version is available, the one given doesn't match, or the
``[paper]`` link has no DOI to check it against, the pull request can't be
approved automatically and a maintainer reviews it.

**The review compares your code with the paper's method.** It reads the
paper's method section, equations and appendices, and lists every component
of the method (modules, losses, training stages, inputs and labels, cohort,
key hyperparameters and metrics) with where your code implements it. The
review shows this table. A core component that is missing, or that differs
from the paper without being listed under Deviations from the paper, blocks
approval, and the bounty is recorded as complete only when every core
component is implemented as the paper describes. List every difference you
know of under Deviations from the paper, and anything you didn't build under
Not delivered.

You can deliver a bounty over several pull requests. A pull request that
lists items under Not delivered can still be merged; the bounty then stays
open for them. A pull request whose method is not delivered (no citation,
no description of the method, or code that doesn't implement it) is not
approved.

**How a bounty is marked done.** Bounty pull requests are always reviewed by
a maintainer. When yours merges, the status from its AI review (complete, or
partial with what is still missing) is recorded in ``bounty.yaml`` with your
credit, through a pull request a maintainer merges. A maintainer can change the
status with ``/bounty complete`` or ``/bounty partial``; ``/bounty partial`` on a
complete bounty reopens it and clears its credit until it is completed again.

**Research bounties** (category ``research`` in ``bounty.yaml``) pose an
open research question instead of a paper to port; see
:doc:`research_initiative`. Their Bounty section uses the same form, with
``Paper: none (research bounty)``, and "Method described in" names the docs
page or module that documents your experiment protocol. Instead of the
citation, method description, example and deviation requirements above,
they need:

- **A documented protocol**: the research question, the datasets, tasks and
  models compared, the splits and seeds, and the metrics, each mapped to the
  code that implements it.
- **Runnable experiments**: each experiment runs from one script or command,
  with its settings in arguments or a config file.
- **A fair comparison**: every method compared uses the same patient splits,
  seeds and test set, and anything fitted or tuned uses training or
  validation data only.
- **Tests without credentialed data**: tests run on demo or synthetic data,
  with stubs for LLMs and for pretrained weights that need access. Never send
  credentialed data (MIMIC, eICU and other PhysioNet datasets) to a
  third-party API such as an LLM service.

Maintainers run the full experiments on credentialed data. A maintainer
reviews every research bounty pull request: the AI review still checks it
and gives the bounty's status, but doesn't approve it.

Review Process
--------------

1. **Fork** `PyHealth <https://github.com/sunlabuiuc/PyHealth/fork>`_.
2. **Submit a pull request** against the ``master`` branch, with "Allow edits by
   maintainers" enabled.
3. **Wait to be labeled** for AI review, or ask for a review on
   `Discord <https://discord.gg/mpb835EHaX>`_.
4. **Check your label:**

   - ``status: manual``: wait for a maintainer to review and approve your pull request.
   - ``status: automatic``: comment ``/review`` to get an AI review. Push your fixes
     and comment ``/review`` again whenever you want another review. **Once the AI
     approves your latest commit, comment** ``/merge`` **to merge your pull request
     into PyHealth yourself.**

A pull request switches to ``status: manual``:

- right away, if the AI review finds text aimed at reviewers or AI models
  (prompt injection);
- right away, if it claims a bounty the review has no paper to check against:
  a research bounty, a bounty whose ``bounty.yaml`` entry has no paper link,
  or one ``bounty.yaml`` doesn't list;
- right away, if it claims a paper bounty and the review can't read the
  paper's text from arXiv (no arXiv version, or one whose title doesn't match).
  The AI review then records the bounty as partial at most, and a maintainer
  records it complete after checking the code against the paper;
- right away, if the review read the ``arXiv version:`` you gave, so a
  maintainer can confirm it is the paper;
- when you've used up your 10 AI reviews. The limit counts the reviews you
  request since the ``status: automatic`` label was last added; reviews a
  maintainer starts don't count;
- after one warning, if it:

  - changes any file outside ``docs/``, ``examples/``, ``pyhealth/``,
    ``test-resources/`` and ``tests/``,
  - changes the core of the library: base classes such as ``BaseModel`` or
    ``BaseDataset``, the Trainer, or other shared code. Changing the API of your
    own model, dataset or task is not a core change, but state any breaking
    change clearly in the description and docs. Neither is adding your new
    component's import to a package ``__init__.py``, such as
    ``pyhealth/models/__init__.py``, or
  - has a high-severity problem on a change that would otherwise be approved.

  The first time, the review asks for changes and warns you. If a later
  review finds the same problem, the pull request switches to manual.

It never switches to manual because it is too large for AI review (clear
notebook outputs or split the pull request, then comment ``/review`` again),
because you pushed during a review (the new commit is reviewed instead), or
because a review couldn't finish (comment ``/review`` to try again).

Getting Help
============

If you need assistance:

- Check existing issues and discussions on GitHub
- Review similar implementations in the codebase
- Reach out to maintainers through GitHub issues
- Consider using LLMs to help with code formatting and documentation

We appreciate your contributions to making PyHealth better for the healthcare AI community!