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

Optional NeuroKit2 preprocessing
--------------------------------

The default SciPy BVP backend remains unchanged. To enable epochwise
NeuroKit2 preprocessing, install the optional dependency:

.. code-block:: bash

    pip install neurokit2

For example:

.. code-block:: python

    from pyhealth.tasks import SleepStagingDREAMT

    task = SleepStagingDREAMT(
        bvp_backend="neurokit2",
        context_seconds=5,
        recording_rate=100,
        window_epochs=100,
    )

Setting ``recording_rate=100`` selects the synchronized 100 Hz recording
instead of the default 64 Hz wearable recording. The default output
grid remains 25 Hz, producing 750 IBI values per 30-second epoch.

Context-aware IBI extraction
----------------------------

With the NeuroKit2 backend, ``context_seconds=0`` performs independent
epochwise extraction. A positive value includes surrounding BVP samples
before extraction and crops the resulting IBI signal to the original
epoch boundaries.

Context is used only when the surrounding signal is finite and its
timestamps are continuous. Missing or invalid context, or unsuccessful
expanded extraction, falls back to independent epochwise extraction
when available.

The context option requires BVP processing with NeuroKit2. It does not
apply to the device-provided IBI backend.

Positive context uses future samples and is therefore intended for
retrospective sleep staging, not strictly causal online inference.

For a controlled context ablation, compare zero and five seconds of
context using the same NeuroKit2 backend, recording rate, patient splits,
model settings and random seeds.

These optional settings support reproducible preprocessing comparisons.
They do not establish improved clinical performance or reproduce the
published WatchSleepNet results by themselves.
