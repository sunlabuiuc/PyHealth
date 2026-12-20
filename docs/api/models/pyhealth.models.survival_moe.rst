Survival MoE
============

This module adds fixed-distribution experts and optional
top-k routing for discrete-time survival with right-censoring. Fixed expert
PMFs are shared across patients; a patient-dependent router mixes them.
``expert_type`` accepts only ``"fixed"`` (the default).

Each expert PMF is a softmax over its bin logits. For an observed event in bin
``j``, the likelihood is ``pmf[j]``; for a censored sample it is the inclusive
tail ``survival[j] = sum(pmf[j:]) = P(bin >= j)``. The ``nll`` output is the
batch mean of the negative log likelihood, with likelihoods clamped below at
``1e-8`` for numerical stability. The total ``loss`` also includes the weighted
load-balancing penalty. The fixed head does not use cumulative MTLR decoding.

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

The wrapper stores ``time_grid`` as the bin upper-edge values in a registered
buffer, retained in checkpoints and moved with the model. Under the SUPPORT2
example's step-curve convention, ``S(t) = P(T > t)``: column 0 of ``y_prob``
is always 1 and represents ``t < time_grid[0]``. For
``1 <= j < num_time_bins``, column ``j`` is ``S(t)`` for
``t in [time_grid[j-1], time_grid[j])``, rather than at ``time_grid[j]``.
The example's ``_survival_from_pmf`` evaluator returns zero for
``t >= time_grid[-1]``; this final interval has no output column.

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

The :download:`SUPPORT2 results report <../../../examples/support2_survival_moe_results.md>`
provides CSV preparation, training/evaluation settings, performance tables,
artifact-generation details, and reproduction commands. The two scripts
intentionally share preprocessing, splits, training, metrics, and routing
analysis through internal helpers in ``examples.support2_experiment``.

Run a short synthetic execution check:

.. code-block:: console

    python -m examples.support2_survival_moe --synthetic --seeds 11 --max-epochs 1 --batch-size 64 --device cpu

The hand-calculated C-index/Brier scoring tests require scikit-survival and
report skips when it is missing. It is not declared in the standard test
environment, so these two tests skip in standard CI unless the optional example
dependency is installed. Other helper tests and the neural experiment smoke
test run without it; the smoke test mocks scoring and classical models.

The scorer delegates C-index and Brier calculations to scikit-survival. Its
Brier API accepts separate training and test outcomes, fitting censoring weights
on training patients; ``pyhealth.metrics.survival.ipcw_brier_score`` estimates
those weights from the evaluated cohort. Keeping this backend preserves the
recorded experiment's evaluation protocol.

.. autoclass:: pyhealth.models.survival_moe.SurvivalMoE
    :members:

.. autoclass:: pyhealth.models.survival_moe.SurvivalMoEModel
    :members:
