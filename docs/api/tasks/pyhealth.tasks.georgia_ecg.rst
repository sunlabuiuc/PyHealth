Georgia ECG Multilabel Classification
=============================================

Loads and processes Georgia ECG recordings through CardiologyDataset
for multilabel classification.

Each recording has 12 leads sampled at 500 Hz. Recordings shorter than
5,000 samples are padded with zeros on the left, then normalized using
training set statistics.

Training selects a random 1250 sample window from each recording.
Evaluation uses overlapping 1250 sample windows, moving forward
625 samples at a time and adding padding at the end. Labels stay
attached to their recording and follow the configured order of 30 codes.

The loader reads label_order.json, split_seed1.npz, and
normalization_seed1.npz from the processed data folder. It matches
the saved splits to samples by recording ID.

API Reference
-------------

.. automodule:: pyhealth.tasks.georgia_ecg
    :members:
    :show-inheritance: