.. _cpbench-group-conditional:

pyhealth.benchmarks.cpbench.adapters.group_conditional
======================================================

The model must be multiclass, and every calibration and test sample must have a
raw field named by the method's ``group_key`` (default ``"subgroup"``). The field
stays outside the task schemas. CPBench passes calibration scores, labels and
groups to ``calibrate`` and test groups to ``forward``, so ``calibration_kwargs``
must be empty. With a cache directory, CPBench rebuilds the splits to read the
groups and checks that they match the cached predictions row by row:

.. code-block:: python

    from examples.cpbench.synthetic_data import (
        GroupedSyntheticDataset,
        SyntheticTask,
    )
    from pyhealth.benchmarks import Evaluation
    from pyhealth.benchmarks.cpbench import CPBench
    from pyhealth.calib.predictionset import GroupConditionalConformal
    from pyhealth.datasets import PatientSplit
    from pyhealth.models import MLP

    group_evaluation = Evaluation({
        # Each sample has a raw "subgroup" field ("a" or "b") outside the schemas.
        "dataset": {"class": GroupedSyntheticDataset, "params": {"seed": 5}},
        "task": {"class": SyntheticTask, "params": {"mode": "multiclass"}},
        "model": {
            "class": MLP,
            "params": {"embedding_dim": 8, "hidden_dim": 8},
            "training": {"epochs": 1},
        },
        "method": {
            "class": GroupConditionalConformal,
            "params": {"alpha": {"a": 0.1, "b": 0.2}, "random_state": 17},
        },
        "metrics": ["accuracy", "miscoverage_overall_ps", "set_size"],
        "protocol": {
            "split": {
                "class": PatientSplit,
                "params": {"ratios": [0.4, 0.4, 0.2], "seed": 5},
            },
            "seed": 17,
            "batch_size": 16,
            "device": "cpu",
            "order": "dataset",
            "feedback": "none",
        },
    })

    result = CPBench().evaluate([group_evaluation])[group_evaluation]
    assert result.status == "success", result.metadata

Shared evaluation and cache settings are documented in
:doc:`pyhealth.benchmarks.cpbench`.

API Reference
-------------

.. autofunction:: pyhealth.benchmarks.cpbench.adapters.group_conditional.run
