pyhealth.datasets.HBNEEGDataset
===============================

HBN-EEG is the EEG part of the Child Mind Institute Healthy Brain Network:
128-channel recordings of children and adolescents during six paradigms
(resting state, surround suppression, movies, contrast change detection,
sequence learning, symbol search), in BIDS, with four psychopathology factors
per participant derived from the Child Behavior Checklist. This loader reads
the 100 Hz releases of the EEG Foundation Challenge 2025, one row per
recording, and downloads the mini releases (20 participants each) from their
public bucket. The default task is
:class:`~pyhealth.tasks.HBNPsychopathologyRegression`.

Dataset paper: S. Y. Shirazi et al., `HBN-EEG: The FAIR implementation of the
Healthy Brain Network (HBN) electroencephalography dataset
<https://doi.org/10.1101/2024.10.03.615261>`_, bioRxiv, 2024. Data:
https://eeg2025.github.io/data/ (CC-BY-SA 4.0).

.. autoclass:: pyhealth.datasets.HBNEEGDataset
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.datasets.hbn_eeg.download_hbn_mini_release

.. autofunction:: pyhealth.datasets.hbn_eeg.hbn_release_folders
