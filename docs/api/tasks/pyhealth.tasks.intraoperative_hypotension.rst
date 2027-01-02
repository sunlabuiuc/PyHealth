pyhealth.tasks.intraoperative_hypotension
=========================================

Overview
--------

Predicts from a short waveform window whether hypotension (mean arterial
pressure below 65 mmHg for at least one minute) starts within the next five
minutes of an operation. Use it with :class:`pyhealth.datasets.VitalDBDataset`.

Windows are taken at a fixed stride, instead of being picked by what happens
next, which limits the selection bias described by `Enevoldsen and Vistisen
(2022) <https://doi.org/10.1097/ALN.0000000000004320>`_. A window is skipped if
its input is unusable or the patient is already hypotensive.

One more rule does depend on what happens next. A window is also skipped if more
than 10% of the time in its horizon is not covered by pressure readings, because
the label is made from them. Gaps of up to 10 seconds between readings count as
covered; longer gaps do not. Readings can go missing during an event, so this may drop
positive windows more often than negative ones. Set ``min_map_coverage=0`` to
turn the rule off; events hidden by missing readings are then labeled 0.

The horizon can pass the end of the operation, so an event that starts up to
five minutes after it still counts.

Each sample also carries the current mean arterial pressure, so that a model can
be compared with the baseline of predicting from that value alone.

The tests use synthetic recordings. The ones that parse the real ``.vital``
format need the optional ``vitaldb`` package, so they are skipped where it is
not installed, as in the project's CI.

API Reference
-------------

.. automodule:: pyhealth.tasks.intraoperative_hypotension
    :members:
    :undoc-members:
    :show-inheritance:
