pyhealth.tasks.TMED2AorticStenosis
==================================

The task yields one variable-length image bag per study. A patient with
multiple scans can yield multiple samples. The encoded severity labels
follow the reference ordering: no AS (0), early AS (1), significant AS (2).
Optional per-image relevance values are kept in bag order and are available
to the supervised attention loss during training.

The loader supplies this task by default. Use it explicitly to make the
task and split visible in a training script.

.. code-block:: python

    from pyhealth.tasks import TMED2AorticStenosis

    train, val, test = dataset.set_task(
        TMED2AorticStenosis(), split=dataset.official_split
    )

.. autoclass:: pyhealth.tasks.TMED2AorticStenosis
    :members:
