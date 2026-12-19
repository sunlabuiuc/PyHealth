pyhealth.datasets.MedNLIDataset
===============================

Overview
--------

MedNLI v1.0.0 (Romanov & Shivade, 2018) has 14,049 premise/hypothesis pairs.
The premises come from MIMIC-III clinical notes, and clinicians wrote the
hypotheses and labeled each pair ``entailment``, ``contradiction`` or
``neutral``. To download it you need a credentialed PhysioNet account and a
signed data use agreement. Point ``root`` at the folder with
``mli_train_v1.jsonl``, ``mli_dev_v1.jsonl`` and ``mli_test_v1.jsonl``.

Pass :class:`~pyhealth.datasets.MedNLIOfficialSplit` to ``set_task`` if you
want the official train/dev/test split.

Source: `MedNLI on PhysioNet <https://physionet.org/content/mednli/1.0.0/>`_

API Reference
-------------

.. autoclass:: pyhealth.datasets.MedNLIDataset
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.datasets.MedNLIOfficialSplit
    :members:
    :show-inheritance:
