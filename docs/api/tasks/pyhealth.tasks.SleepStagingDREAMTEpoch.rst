pyhealth.tasks.SleepStagingDREAMTEpoch
======================================

.. autoclass:: pyhealth.tasks.sleep_staging_dreamt_epoch.SleepStagingDREAMTEpoch
    :members:
    :undoc-members:
    :show-inheritance:

Purpose and distinction
-----------------------

``SleepStagingDREAMTEpoch`` supports independent classification of
individual sleep epochs, including the MLP baseline in
``examples/eeg/sleep_staging/dreamt_sleep_staging_mlp.py``.

Unlike ``SleepStagingDREAMT``, which constructs windows of epochs
on a resampled IBI grid for sequence models such as WatchSleepNet,
this task retains sample-level IBI within each epoch. At the default
64 Hz sampling rate and 30-second duration, each epoch contains
1920 IBI values.

Each sample contains a ``signal`` array and a single integer
``label``. The signal shape is ``(1, 1920)`` by default or
``(1920, 1)`` with ``sequence_first=True``.

Setting ``window_epochs=1`` in ``SleepStagingDREAMT`` does not
provide the same sample representation or output interface.
Both tasks support three-class sleep staging, but serve different
model input requirements.

Usage
-----

The default configuration processes BVP recordings and converts each
30-second epoch into an IBI sequence. BVP mode requires the optional
NeuroKit2 dependency, which can be installed with
``pip install neurokit2``. Precomputed IBI mode does not require
NeuroKit2.

To use BVP mode:

.. code-block:: python

    from pyhealth.tasks import SleepStagingDREAMTEpoch

    task = SleepStagingDREAMTEpoch()

To use precomputed IBI values instead, set ``signal_type="IBI"``:

.. code-block:: python

    task = SleepStagingDREAMTEpoch(signal_type="IBI")

The input column names can also be customized:

.. code-block:: python

    task = SleepStagingDREAMTEpoch(
        signal_type="IBI",
        ibi_column="PulseInterval",
        stage_column="Stage",
    )

The task maps sleep stages to three classes: Wake (0), NREM (1), and
REM (2). Its default output signal shape is ``(1, 1920)``.


For temporal models such as TCN, set ``sequence_first=True`` to preserve
the time dimension as the first signal dimension. This changes the output
shape to ``(1920, 1)`` for the default 64 Hz sampling rate and 30-second
epochs:

.. code-block:: python

    task = SleepStagingDREAMTEpoch(sequence_first=True)
