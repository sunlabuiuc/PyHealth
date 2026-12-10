pyhealth.datasets.CCEPECoGDataset
=================================

Overview
--------

The CCEP ECoG dataset holds single-pulse electrical stimulation (SPES)
recordings of 74 patients with drug-resistant epilepsy, aged 4 to 51,
recorded with subdural ECoG grids and strips at the University Medical
Center Utrecht. Pairs of neighbouring electrodes were stimulated with single
pulses every 5 seconds, and the evoked responses (cortico-cortical evoked
potentials) were recorded at 2048 Hz on all other electrodes, with 1 to 11
trials per pair. The recordings are in BrainVision format, organized with
BIDS. ``electrodes.tsv`` gives the position of every electrode (MNI space)
and its clinical marks, including the seizure onset zone and the resected
tissue. The data are open under the CC0 license, with no registration.

Point ``root`` at the downloaded folder, the one holding
``participants.tsv`` and the ``sub-ccepAgeUMCU*`` folders. The dataset
writes one metadata row per recording, with its ``channels.tsv``,
``events.tsv`` and ``electrodes.tsv``, and the age and sex of the patient.
It reads no signal. The default task, ``SPESSOZLocalization``, averages the
trials of each stimulated pair, caches the result and labels the stimulated
electrodes with the seizure onset zone. Split the samples by patient.

The full dataset is about 269 GB. Patients can be downloaded one at a time
with ``aws s3 sync --no-sign-request s3://openneuro.org/ds004080/<sub>
<root>/<sub>``. The recordings (``.eeg`` files) are only needed to build the
cache of a patient and can be deleted afterwards; keep the ``.vhdr``,
``.vmrk`` and ``.tsv`` files, which the index lists.

Only 36 of the 74 patients have an electrode marked as seizure onset zone,
and the task skips patients without a stimulated one.

Source: `OpenNeuro ds004080 <https://openneuro.org/datasets/ds004080>`_
(version 1.2.4), described in van Blooijs et al., Nature Neuroscience, 2023.

API Reference
-------------

.. autoclass:: pyhealth.datasets.CCEPECoGDataset
    :members:
    :undoc-members:
    :show-inheritance: