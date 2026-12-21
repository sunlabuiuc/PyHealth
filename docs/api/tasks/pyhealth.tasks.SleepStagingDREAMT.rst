pyhealth.tasks.SleepStagingDREAMT
=================================

Sleep staging task for the DREAMT dataset, inspired by the preprocessing in
Wang et al. It is not an exact reproduction: by default, beats are detected in
the BVP waveform with a lightweight SciPy stand-in for the paper's NeuroKit
pipeline, so results can differ from NeuroKit's.

Each night is divided into 30-second epochs. By default, inter-beat intervals
(IBI) are derived from the blood volume pulse (BVP) signal, or taken from the
dataset's IBI column with ``ibi_source="e4"``. IBI values above 2 seconds are
treated as missing and, by default, filled with zero as in the paper.

Paper:
    Wang et al. "WatchSleepNet: A Novel Model and Pretraining Approach for
    Advancing Sleep Staging with Smartwatches." CHIL 2025 (PMLR 287).

.. autoclass:: pyhealth.tasks.SleepStagingDREAMT   
   :members:
   :undoc-members:
   :show-inheritance:
