.. _cpbench-label-shift:

pyhealth.benchmarks.cpbench.adapters.label_shift
================================================

LabelShift uses this adapter. Data, task and model must share one multiclass
label encoding. Without an estimator, ``calibration_kwargs`` must supply
``target_label_dist`` in encoded class order. ``source_label_dist`` is optional;
native calibration estimates it from the calibration labels when omitted.

With ``estimator`` set to ``"bbse"`` or ``"em"``, the adapter estimates the
target label mix from unlabeled target-split model outputs and passes that
estimate to native calibration. ``target_label_dist`` is rejected in this mode.
``target_split`` defaults to ``"test"`` and may name ``"validation"`` when the
protocol supplies that split. Estimating from the test split is transductive:
target labels are not used, but the same test outputs are scored. A validation
target split is held out from test scoring, but it may also be used for model
selection, so it is not automatically independent of every training decision.
The estimate and its provenance are recorded under
``Result.metadata["label_shift"]``.

.. code-block:: python

    from examples.cpbench.synthetic_data import SyntheticDataset, SyntheticTask
    from pyhealth.benchmarks import Evaluation
    from pyhealth.benchmarks.cpbench import CPBench
    from pyhealth.calib.predictionset import LabelShift
    from pyhealth.datasets import PatientSplit
    from pyhealth.models import MLP

    label_shift_evaluation = Evaluation({
        # seed controls feature noise; mode generates one integer label per sample.
        "dataset": {
            "class": SyntheticDataset,
            "params": {"seed": 5, "mode": "multiclass"},
        },
        # The task chooses the label processor, without changing the raw labels.
        "task": {"class": SyntheticTask, "params": {"mode": "multiclass"}},
        "model": {
            "class": MLP,
            "params": {"embedding_dim": 8, "hidden_dim": 8},
            "training": {"epochs": 1},
        },
        "method": {
            "class": LabelShift,
            "params": {"alpha": 0.1, "random_state": 17},
            "options": {"estimator": "em"},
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

    result = CPBench().evaluate([label_shift_evaluation])[label_shift_evaluation]
    assert result.status == "success", result.metadata
    assert result.metadata["label_shift"]["estimator"] == "em"

For known target mixes, use ``"calibration_kwargs"`` with
``"target_label_dist"`` instead of ``"estimator"``. Shared evaluation and cache
settings are documented in :doc:`pyhealth.benchmarks.cpbench`.

API Reference
-------------

.. autofunction:: pyhealth.benchmarks.cpbench.adapters.label_shift.run
