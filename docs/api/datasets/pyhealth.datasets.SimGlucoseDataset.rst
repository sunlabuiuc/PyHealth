pyhealth.datasets.SimGlucoseDataset
==================================

Overview
--------

The SimGlucose dataset contains physiological and insulin controller
parameters for 30 virtual patients with type 1 diabetes, consisting
of 10 adults, 10 adolescents, and 10 children.

The dataset contains three source tables:

- ``vpatient_params.csv``: Virtual patient physiological parameters.
- ``Quest2.csv``: Basal-bolus controller parameters.
- ``pid_params.csv``: Proportional-integral-derivative controller parameters.

Each virtual patient is represented by static parameter records.
Blood glucose and insulin trajectories can be generated using
``GlucoseControlTask``.

Getting the Data
----------------

The parameter files are available from the RL4BG repository.
From the PyHealth repository root, run:

.. code-block:: bash

    python examples/glucose_control/setup_rl4bg.py --target .

Set ``root`` to ``bgp/simglucose/params`` when initializing the dataset.

Source: `RL4BG GitHub Repository <https://github.com/MLD3/RL4BG>`_

Reference: `Deep Reinforcement Learning for Closed-Loop Blood Glucose Control
<https://proceedings.mlr.press/v126/fox20a.html>`_ (Fox et al., 2020).

API Reference
-------------

.. autoclass:: pyhealth.datasets.SimGlucoseDataset
    :members:
    :undoc-members:
    :show-inheritance: