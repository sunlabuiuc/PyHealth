pyhealth.datasets.SleepQADataset
================================

Overview
--------

SleepQA is a question answering dataset for sleep health coaching: 7,005
passages from medically reviewed sleep articles, of which 5,000 carry a
human-written factoid question and an extractive answer span (4,000/500/500
train/dev/test). 750 labels also have 5-way annotations. ``root`` is the
``data`` folder of the SleepQA repository (``git clone
https://github.com/IvaBojic/SleepQA``), which holds ``training/`` and
``agreement/``. On first use the dataset writes a flat table
``sleepqa_pyhealth.csv`` into ``root``.

Source: `SleepQA (Bojic et al., ML4H 2022 Workshop) <https://github.com/IvaBojic/SleepQA>`_

API Reference
-------------

.. autoclass:: pyhealth.datasets.SleepQADataset
    :members:
    :undoc-members:
    :show-inheritance:
