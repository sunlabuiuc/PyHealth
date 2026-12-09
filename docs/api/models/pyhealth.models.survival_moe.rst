Survival MoE
============

This module adds fixed-distribution experts and optional
top-k routing for discrete-time survival with right-censoring. Fixed expert
PMFs are shared across patients; a patient-dependent router mixes them.
``expert_type`` accepts only ``"fixed"`` (the default).

``SurvivalMoE`` is a standalone PyTorch ``nn.Module``.
``SurvivalMoEModel`` is its PyHealth ``BaseModel`` wrapper for dense tensor
features and discrete survival labels. The existing
:class:`~pyhealth.models.personalized_survival_moe.PersonalizedSurvivalMoE`
already subclasses ``BaseModel`` and provides the personalized architecture,
categorical embeddings, and dropout. Use that model and
``examples/support2_survival_personalized_moe.py`` for personalized experts.

The comparison reuses ``PersonalizedSurvivalMoE(num_experts=1)`` as
``personalized_single`` because it already implements the cumulative-increment
MTLR decoder. Separate ``"mtlr"`` and ``"personalized"`` modes are not supported;
requests for them direct users to the existing model.
This module does not implement the paper's Adjustable MoE head.

PyHealth example
----------------

The dataset supplies one dense tensor feature and two tensor labels:
``duration_bin`` (zero-based bin index) and ``event`` (1 observed, 0 censored).
Fit preprocessing and the time grid on training patients only.

.. code-block:: python

    import torch
    from pyhealth.datasets import create_sample_dataset
    from pyhealth.models import SurvivalMoEModel

    # Toy training data; grid values would normally be fitted on training times.
    train_time_grid = [10.0, 20.0, 30.0]
    dataset = create_sample_dataset(
        samples=[
            {"features": [0.0, 1.0], "duration_bin": 0, "event": 1},
            {"features": [1.0, 0.0], "duration_bin": 1, "event": 0},
        ],
        input_schema={"features": "tensor"},
        output_schema={
            "duration_bin": ("tensor", {"dtype": torch.int64}),
            "event": ("tensor", {"dtype": torch.int64}),
        },
        in_memory=True,
    )
    model = SurvivalMoEModel(
        dataset=dataset,
        input_dim=2,
        num_time_bins=len(train_time_grid),
        num_experts=2,
        expert_type="fixed",
        top_k=1,
        time_grid=train_time_grid,
    )
    output = model(
        features=torch.tensor([[0.0, 1.0], [1.0, 0.0]]),
        duration_bin=torch.tensor([0, 1]),
        event=torch.tensor([1, 0]),
    )
    output["loss"].backward()

The wrapper stores ``time_grid`` as checkpoint metadata for mapping output
columns back to time units; it moves with the model as a registered buffer.
Forward and loss operate on bin indices and do not use it to discretize labels
or interpolate survival curves. The wrapper returns ``y_prob`` (survival by bin),
``pmf``, and ``routing``. Labeled batches also return ``y_true`` with duration-bin
and event columns, plus ``loss``, ``nll``, and ``load_balance``.
``SurvivalMoE`` uses inclusive survival tails, ``P(bin >= j)``; the existing
personalized model returns ``P(bin > j)`` for finite bins and has an overflow
category. Do not interchange their survival arrays or grids without conversion.

The wrapper can train with PyHealth's ``Trainer`` using the returned loss.
Its tensor labels give ``model.mode=None``; evaluate C-index, IPCW Brier scores,
and calibration with censoring-aware metrics in a custom evaluation loop.
Top-k routing applies to fixed experts only. It uses sparse weights in the
forward pass and a straight-through dense-routing gradient for training,
including top-1.

SUPPORT2 experiments
--------------------

Install these extra packages for the examples, in addition to PyHealth:

.. code-block:: console

    python -m pip install "scikit-survival==0.25.0" "osqp>=0.6.3,<1.0.0"

Download the `UCI SUPPORT2 CSV
<https://archive.ics.uci.edu/static/public/880/data.csv>`_, rename its ``id``
column to ``sno``, and save it as ``data/support2/support2.csv``. Keep ``death``
and ``d.time`` as provided. No external preprocessing notebook is needed.

From the repository root, run this Python snippet to create the CSV:

.. code-block:: python

    from pathlib import Path
    import pandas as pd
    from examples.support2_experiment import load_support2

    csv_path = Path("data/support2/support2.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    source = "https://archive.ics.uci.edu/static/public/880/data.csv"
    frame = pd.read_csv(source).rename(columns={"id": "sno"})
    frame.to_csv(csv_path, index=False)
    data = load_support2(csv_path)  # Validate IDs and survival labels.

``load_support2`` requires these columns:

* ``sno``: unique, nonmissing patient IDs, read as strings by the loader.
* ``d.time``: finite, strictly positive follow-up durations in days.
* ``death``: binary outcome indicators, 1 for observed death and 0 for censoring.

The example uses a raw DataFrame loader instead of ``Support2Dataset``'s
event-table interface to share split-specific scikit-learn preprocessing among
the neural, Coxnet, and RSF models and to accept synthetic tables with arbitrary
covariates. It reads the same source CSV; it is not a replacement dataset class.

Retain the source patient covariates: at least one feature must remain after
the script excludes IDs and outcome/post-entry columns such as ``hospdead``,
``dnr``, and ``dnrday``. Numeric and categorical covariates may contain missing
values. Do not scale or impute the whole CSV before splitting.

The scripts validate patient IDs and outcomes, exclude outcome/post-entry
features, and fit imputation, encoding, scaling, and the time grid on training
patients only. Splits are stratified 80/10/10 train/validation/test.

The ablation script intentionally imports ``load_support2``, ``prepare_split``,
``_train_neural_model``, ``_evaluation_times``, ``_survival_from_pmf``,
``_score_predictions``, and ``_cluster_stability`` from the comparison script.
Sharing keeps preprocessing, splits, training, evaluation horizons, metrics,
and routing analysis identical; these private helpers are internal example code.

Run fixed MoE, single-expert ``PersonalizedSurvivalMoE``, regularized Cox PH
(Coxnet), and random survival forest:

.. code-block:: console

    python -m examples.support2_experiment --csv data/support2/support2.csv

Run fixed-expert ablations A1 (load-balancing weight), A2 (time-grid size with
backbone width and expert count fixed), and A3 (dense/top-1/top-2 routing):

.. code-block:: console

    python -m examples.support2_survival_moe --csv data/support2/support2.csv --max-epochs 200 --batch-size 64 --seeds 11 22 33 44 55 --device cuda

This specifies a 200-epoch cap, batch size 64, seeds 11/22/33/44/55, and CUDA.
Use ``--device cpu`` for a CPU run, or ``--device auto`` to select CUDA when
available and CPU otherwise. These are the settings for a full fixed-expert run.

A short synthetic execution check is available:

.. code-block:: console

    python -m examples.support2_survival_moe --synthetic --seeds 11 --max-epochs 1 --batch-size 64 --device cpu

The ablations write ``ablation_by_seed.csv``, ``ablation_summary.csv``,
``ablation_assignments.csv``, and ``ablation_routing_stability.csv`` under
``outputs/support2_ablations``. The baseline comparison writes metrics, paired
differences against ``personalized_single`` in
``paired_differences_vs_personalized_single.csv``, fixed-expert assignments,
routing stability, and cluster profiles under ``outputs/support2_survival_moe``.
Keep the source CSV and patient-level outputs out of version control.

The hand-calculated C-index/Brier scoring tests require scikit-survival and
report skips when it is missing. Other helper tests and the neural experiment
smoke test run without it; the smoke test mocks scoring and classical models.

For recorded full-data comparisons, the A1/A2/A3 performance tables, findings,
and per-seed result files, see
``examples/support2_survival_moe_results.md`` in the repository.

Earlier personalized results used the removed duplicate implementation and do
not validate these fixed-expert ablations. The existing personalized example
uses the paper's 42-feature setup, including ``dnr``/``dnrday``, categorical
embeddings, and a different time grid and evaluation protocol. These scripts
exclude post-entry/outcome features and use their own splits and horizons;
results are not a direct numerical reproduction of that example or the paper.
For the single-expert comparison, both PMFs pass through the shared
``_survival_from_pmf`` evaluator; their native survival arrays are not mixed.

.. autoclass:: pyhealth.models.survival_moe.SurvivalMoE
    :members:

.. autoclass:: pyhealth.models.survival_moe.SurvivalMoEModel
    :members:
