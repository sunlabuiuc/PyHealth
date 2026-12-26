"""Choose a method's hyperparameters on the tune part, then run it as usual.

Each candidate is evaluated by the method's own adapter on two patient-disjoint halves
of the validation (tune) part: it is calibrated on one half and scored on the other. One
rule serves every method with a target ``alpha``: candidates that reach coverage
``1 - alpha`` on that half come first, and among them the smallest mean prediction set
wins (the criterion Angelopoulos et al., 2021, use for the RAPS parameters); if none
reaches it, the closest does. Without the coverage condition, a method that lacks a
finite-sample guarantee could win by covering less. Methods that control another risk,
or take no ``alpha``, are chosen by set size alone. The calibration and test parts are
never seen while choosing.
"""

from copy import deepcopy
from dataclasses import replace
from itertools import product

from pyhealth.benchmarks import Evaluation

TUNING_METRIC = "set_size"
COVERAGE_METRIC = "miscoverage_overall_ps"
# their alpha bounds another risk (a false negative rate), not miscoverage
_OTHER_RISK = ("ConformalRiskControl", "LearnThenTest")


def candidates(grid):
    """Every combination of a parameter grid, in the grid's order.

    Examples:
        >>> candidates({"a": [1, 2], "b": [3]})
        [{'a': 1, 'b': 3}, {'a': 2, 'b': 3}]
    """
    names = list(grid)
    return [dict(zip(names, values)) for values in product(*(grid[n] for n in names))]


def run_tuned(evaluation, cache_dir, run):
    """Run ``evaluation`` with ``run``, first tuning it if its method asks for it.

    ``method.options["tune"]`` maps parameter names to candidate values. ``run`` is
    called as ``run(evaluation, cache_dir)``. The chosen values are returned in the
    result's metadata under ``tuned_params``, with ``tuned_coverage_met`` where the
    coverage condition applies. A candidate that fails raises, so a choice is never
    made among only the candidates that happened to work.

    Examples:
        >>> result = run_tuned(evaluation, cache_dir, adapters.run)  # doctest: +SKIP
    """
    grid = evaluation.params["method"].get("options", {}).get("tune")
    if not grid:
        return run(evaluation, cache_dir)

    base = deepcopy(dict(evaluation.params))
    del base["method"]["options"]["tune"]

    def with_params(chosen, **protocol):
        params = deepcopy(base)
        params["method"].setdefault("params", {}).update(chosen)
        params["protocol"].update(protocol)
        return params

    method = base["method"]
    alpha = method.get("params", {}).get("alpha")
    covers = (
        isinstance(alpha, (int, float))
        and not isinstance(alpha, bool)
        and getattr(method.get("class"), "__name__", "") not in _OTHER_RISK
    )

    scores = []
    for candidate in candidates(grid):
        params = with_params(candidate, tuning=True)
        params["metrics"] = [TUNING_METRIC] + ([COVERAGE_METRIC] if covers else [])
        result = run(Evaluation(params), cache_dir)
        if result.status != "success":
            raise ValueError(
                f"tuning candidate {candidate} failed: {result.metadata.get('error')}"
            )
        shortfall = 0.0
        if covers:  # how far below the target coverage
            shortfall = max(0.0, float(result.metrics[COVERAGE_METRIC]) - alpha - 1e-9)
        scores.append(((shortfall, float(result.metrics[TUNING_METRIC])), candidate))

    (shortfall, _), best = min(scores, key=lambda item: item[0])  # ties: grid order
    result = run(Evaluation(with_params(best)), cache_dir)
    chosen = {"tuned_params": best}
    if covers:
        chosen["tuned_coverage_met"] = shortfall == 0.0

    return replace(result, metadata={**result.metadata, **chosen})
