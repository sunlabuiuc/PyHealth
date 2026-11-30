Glucose Control (SimGlucose)
===========================

Overview
--------

The ``GlucoseControlTask`` generates expert demonstration trajectories
for closed-loop blood glucose control using the RL4BG simulator and a
rule-based basal-bolus insulin controller.

The task uses physiological and controller parameters from
:doc:`../datasets/pyhealth.datasets.SimGlucoseDataset` to simulate
virtual patients with type 1 diabetes.

The generated transitions can be used to initialize a replay buffer
for reinforcement learning algorithms.

Task Inputs and Outputs
-----------------------

Each sample represents one simulation transition.

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Field
     - Default shape
     - Description
   * - ``state``
     - (96,)
     - Current glucose and insulin history.
   * - ``action``
     - (1,)
     - Normalized insulin action between 0 and 1.
   * - ``reward``
     - (1,)
     - Magni risk-based reward by default.
   * - ``next_state``
     - (96,)
     - Glucose and insulin history after the action.
   * - ``done``
     - (1,)
     - Simulator termination indicator.
   * - ``truncated``
     - (1,)
     - Simulation time-limit indicator.

The default state contains four hours of glucose and insulin
history sampled at five-minute intervals.

All six transition fields use the ``tensor`` input processor.
The output schema is empty because reinforcement learning does
not require supervised target labels.

Example
-------

First, install the RL4BG simulator from the PyHealth repository root:

.. code-block:: bash

    python examples/glucose_control/setup_rl4bg.py --target .

Generate expert demonstrations for a single virtual patient:

.. code-block:: python

    from pyhealth.datasets import SimGlucoseDataset, get_dataloader
    from pyhealth.tasks import GlucoseControlTask

    dataset = SimGlucoseDataset()

    task = GlucoseControlTask(
        duration_hrs=24,
        history_hrs=4,
        seed=1,
        patient_id="adult#001",
    )

    sample_dataset = dataset.set_task(task, num_workers=1)

    loader = get_dataloader(
        sample_dataset,
        batch_size=32,
        shuffle=False,
    )

    batch = next(iter(loader))
    print(batch["state"].shape)
    print(batch["action"].shape)

References
----------

- Paper: `Deep Reinforcement Learning for Closed-Loop Blood Glucose Control
  <https://proceedings.mlr.press/v126/fox20a.html>`_
- Original implementation: https://github.com/MLD3/RL4BG


API Reference
-------------

.. autoclass:: pyhealth.tasks.GlucoseControlTask
    :members:
    :undoc-members:
    :show-inheritance: