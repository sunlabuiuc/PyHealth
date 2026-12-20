LabTOP lab value prediction on HiRID
====================================

The `LabTOP <https://proceedings.mlr.press/v287/im25a.html>`_ task uses ICU
observations and medication history to predict a numeric observation value
and its unit. Load the raw tables as described in the
:doc:`HiRID dataset guide <../datasets/pyhealth.datasets.HIRIDDataset>`.
The processor uses the variable reference table for item names and units,
selects stays of at least six hours, and encodes events with ten-minute
time bins and weekday tokens.

Training and inference samples
------------------------------

Start with the tokenizer and three disjoint lists of admission IDs:
``train_ids``, ``valid_ids`` and ``test_ids``. Fit item selection on training
admissions, then call ``dataset.set_task()`` once to build or load a cached
:class:`~pyhealth.datasets.SampleDataset` for training and validation.

.. code-block:: python

    from torch.utils.data import Subset
    from pyhealth.tasks.labtop import LabTOPHiRIDProcessor, LabTOPHiRIDTask

    processor = LabTOPHiRIDProcessor(tokenizer, dataset.variable_reference_path)
    processor.fit(dataset.get_patient(pid) for pid in train_ids)
    task = LabTOPHiRIDTask(processor, [*train_ids, *valid_ids], lab_only=True)
    samples = dataset.set_task(task)

    def stays_for(patient_ids):
        indices = [i for pid in patient_ids for i in samples.patient_to_index.get(pid, ())]
        return Subset(samples, indices)

    train_dataset = stays_for(train_ids)
    valid_dataset = stays_for(valid_ids)

Held-out inference uses the same fitted processor to yield prediction prompts:

.. code-block:: python

    test_prompts = (
        row
        for pid in test_ids
        for row in processor.make_inference_dataset(dataset.get_patient(pid))
    )

Testing
-------

``tests/core/test_labtop_task.py`` checks item selection, tokenization, target
masks, collation and held-out prompt construction using synthetic patients.

API
---

.. autoclass:: pyhealth.tasks.labtop.LabTOPHiRIDTask
    :members:
    :show-inheritance:

.. autoclass:: pyhealth.tasks.labtop.LabTOPHiRIDProcessor
    :members:
