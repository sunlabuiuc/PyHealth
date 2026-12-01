"""The run report: the selected model, why it was chosen, and how the search got there.

A report is built from a run's decision log (the trials) and, when they
exist, the change attribution and the test comparison. It needs no model and
no data, so it can be rebuilt at any time from a run directory
(:func:`load_run`). Every statement is labelled with its evidence:

- **measured:** a score or a gain read from the trials;
- **tested:** a controlled comparison, either an attribution run or two
  trials that differ in one setting;
- **hypothesis:** a proposer's rationale or lesson, not checked by a run.

Reports hold definitions, configs and aggregate scores only, never samples.
"""

from __future__ import annotations

import html
import json
import math
import os
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from itertools import combinations
from typing import Any

from pyhealth.tasks.task_card import DIRECTIONS, TaskCard

from ..search.space import (
    LADDER,
    PipelineConfig,
    SearchSpace,
    _short,
    config_diff,
    with_xgboost,
)
from ..utils.store import RunStore
from . import guardrails
from .records import Trial, _parent_of
from .selection import (
    FOLD_TIE,
    _one_se_sets,
    paired_gain,
    select_simplest,
    select_trial,
)

EVIDENCE = {
    "measured": "a score or gain read from the trials",
    "tested": "a controlled comparison: an attribution run, or two trials that "
              "differ in one setting",
    "hypothesis": "a proposer's rationale or lesson, not checked by a run",
}
"""What each evidence label means."""


@dataclass
class Section:
    """One report section: a title and blocks of content.

    A block is ``("p", text)``, ``("list", [text, ...])``,
    ``("table", [header, ...], [[cell, ...], ...])`` or ``("code", source)``.

    Examples:
        >>> Section("Summary", [("p", "Selected: #3.")]).title
        'Summary'
    """

    title: str
    blocks: list[tuple] = field(default_factory=list)


@dataclass
class Report:
    """A rendered run report.

    Args:
        title: The report title.
        sections: The sections, in order.
        data: The same content as structured data, for ``report.json``.

    Examples:
        >>> report = Report("Run", [Section("Summary", [("p", "Selected: #3.")])])
        >>> print(report.to_markdown())
        # Run
        <BLANKLINE>
        ## Summary
        <BLANKLINE>
        Selected: #3.
        <BLANKLINE>
    """

    title: str
    sections: list[Section]
    data: dict[str, Any] = field(default_factory=dict)

    def to_markdown(self) -> str:
        """The report as Markdown."""
        out = [f"# {self.title}", ""]
        for section in self.sections:
            out += [f"## {section.title}", ""]
            for block in section.blocks:
                if block[0] == "p":
                    out += [block[1], ""]
                elif block[0] == "list":
                    out += [f"- {item}" for item in block[1]] + [""]
                elif block[0] == "table":
                    headers, rows = block[1], block[2]
                    out.append("| " + " | ".join(headers) + " |")
                    out.append("|" + "---|" * len(headers))
                    for row in rows:
                        cells = [str(c).replace("|", "\\|") for c in row]
                        out.append("| " + " | ".join(cells) + " |")
                    out.append("")
                elif block[0] == "code":
                    out += ["```python", block[1].rstrip("\n"), "```", ""]
        return "\n".join(out)

    def to_html(self) -> str:
        """The report as a self-contained HTML page."""
        body = [f"<h1>{_inline(self.title)}</h1>"]
        for section in self.sections:
            body.append(f"<h2>{_inline(section.title)}</h2>")
            for block in section.blocks:
                if block[0] == "p":
                    body.append(f"<p>{_inline(block[1])}</p>")
                elif block[0] == "list":
                    items = "".join(f"<li>{_inline(i)}</li>" for i in block[1])
                    body.append(f"<ul>{items}</ul>")
                elif block[0] == "table":
                    head = "".join(f"<th>{_inline(h)}</th>" for h in block[1])
                    rows = "".join(
                        "<tr>" + "".join(f"<td>{_inline(str(c))}</td>" for c in row)
                        + "</tr>"
                        for row in block[2]
                    )
                    body.append(
                        f'<div class="table"><table><thead><tr>{head}</tr></thead>'
                        f"<tbody>{rows}</tbody></table></div>"
                    )
                elif block[0] == "code":
                    body.append(f"<pre><code>{html.escape(block[1])}</code></pre>")
        return _PAGE.format(title=html.escape(self.title), body="\n".join(body))

    def to_json(self) -> str:
        """The structured content as JSON."""
        return json.dumps(self.data, indent=1, default=str)

    def save(self, path: str) -> None:
        """Writes ``path`` (HTML) and the ``.md`` and ``.json`` next to it."""
        stem = path.removesuffix(".html")
        os.makedirs(os.path.dirname(os.path.abspath(stem)), exist_ok=True)
        for suffix, text in ((".html", self.to_html()), (".md", self.to_markdown()),
                             (".json", self.to_json())):
            with open(stem + suffix, "w") as f:
                f.write(text)


def load_run(
    run_dir: str,
    space: SearchSpace | None = None,
    metric: str | None = None,
    maximize: bool | None = None,
    title: str = "AutoImprove report",
    one_se: bool | None = None,
) -> Report:
    """Builds the report of a run from its directory alone.

    Reads ``trials.jsonl`` and, when present, ``run.json``, ``lessons.json``,
    ``card.json``, ``attribution.json``, ``explain.json``, ``test.json``,
    ``signal.json`` and ``review.json``. Runs written before ``run.json``
    existed need ``metric`` (and ``maximize`` for a metric where lower is
    better). Their selection is recomputed under the rule the report states,
    and the report says so: the search itself may have chosen another trial.

    Args:
        run_dir: The improver's ``run_dir``.
        space: The search space, for plain-language settings and the
            ladder. Defaults to the default space plus XGBoost.
        metric: The metric, if ``run.json`` is missing.
        maximize: Whether larger is better, if ``run.json`` is missing.
        title: The report title.
        one_se: Whether to select with the one-SE rule. Defaults to the
            run's setting, or ``True`` if ``run.json`` is missing. A value
            that differs from the run's re-selects, and the report says so.

    Examples:
        >>> load_run("runs/mortality").save("runs/mortality/report.html")  # doctest: +SKIP
    """
    store = RunStore(run_dir)

    def read(name, default=None):
        value = store.read_json(name)
        return default if value is None else value

    if not store.exists("trials.jsonl"):
        raise FileNotFoundError(f"{run_dir} has no trials.jsonl")
    trials = [Trial.from_dict(r) for r in store.read_trials()]
    settings = read("run.json", {})
    metric = metric or settings.get("metric") or (trials[0].metric_name if trials else "")
    if maximize is None:
        maximize = settings.get("maximize", True)
    cv = any(t.fold_scores for t in trials)
    promote_se = settings.get("promote_se", 1.0 if cv else None)
    saved_one_se = settings.get("one_se", True)
    one_se = saved_one_se if one_se is None else one_se
    rule, notes = settings.get("rule", ""), []
    if not settings or one_se != saved_one_se:
        from .selection import _rule_text

        base = next((t for t in trials if t.agent == "baseline"), None)
        rule = _rule_text(promote_se, one_se, base is not None and not base.error)
        if not settings:
            notes.append("This run was saved without run.json, so its selection "
                         "was recomputed under the selection rule stated below. "
                         "The search itself may have chosen a different trial.")
        else:
            notes.append(f"The search ran with one_se={saved_one_se}; this report "
                         f"re-selects with one_se={one_se}.")
    return build_report(
        trials, metric=metric, maximize=maximize, promote_se=promote_se,
        one_se=one_se, space=space,
        task=settings.get("task", ""), lessons=read("lessons.json", []),
        test=read("test.json"), attribution=read("attribution.json"),
        dropped_models=settings.get("dropped_models", {}),
        rule=rule, title=title, notes=notes,
        card=read("card.json"), explanation=read("explain.json"),
        review=read("review.json", {}),
        confirmed={int(k): v for k, v in read("confirm.json", {}).get(
            "scores", {}).items()},
        pruning=read("prune.json"),
        confirm_se=settings.get("confirm_se", 2.0),
        guardrails=read("evaluations.json", []),
        findings=read("findings.json", []),
        fold_events=settings.get("fold_events"),
        min_events=settings.get("min_events_per_fold", 10),
        signal=read("signal.json"),
    )


def build_report(
    trials: Sequence[Any],
    *,
    metric: str,
    maximize: bool = True,
    promote_se: float | None = 1.0,
    one_se: bool = True,
    space: SearchSpace | None = None,
    task: str = "",
    lessons: Sequence[str] = (),
    test: dict[str, Any] | None = None,
    attribution: dict[str, Any] | None = None,
    dropped_models: dict[str, str] | None = None,
    rule: str = "",
    title: str = "AutoImprove report",
    notes: Sequence[str] = (),
    card: Any = None,
    explanation: dict[str, Any] | None = None,
    review: dict[str, Any] | None = None,
    confirmed: dict[int, list[float]] | None = None,
    pruning: dict[str, Any] | None = None,
    confirm_se: float = 2.0,
    guardrails: Sequence[dict[str, Any]] = (),
    findings: Sequence[str] = (),
    fold_events: Sequence[int] | None = None,
    min_events: int = 10,
    signal: dict[str, Any] | None = None,
) -> Report:
    """Builds a report from a run's trials and, optionally, its test and attribution.

    Test results for a trial other than the current selection (for example,
    saved before the run was extended) are left out with a note, and an
    attribution of another trial is labelled as such.

    Args:
        trials: The trials, in the order run (``Trial`` objects).
        metric: The metric the search optimised.
        maximize: Whether larger scores are better.
        promote_se: The selection's standard-error bound (``None`` without CV).
        one_se: Whether the one-SE rule chose among the candidates.
        space: For plain-language settings and the ladder; defaults to the
            default space plus XGBoost.
        task: The task summary the proposer saw.
        lessons: The proposer's lessons.
        test: The result of ``AutoImprover.evaluate_on_test``.
        attribution: The result of ``AutoImprover.attribute``.
        dropped_models: Models removed before the search, with the error.
        rule: The selection rule in words.
        title: The report title.
        notes: Caveats shown at the top of the summary.
        card: The task's :class:`~pyhealth.tasks.TaskCard` (or its dict).
        explanation: The result of ``AutoImprover.explain``.
        review: Clinician decisions on flags, from ``AutoImprover.approve``.
        confirmed: Confirmation fold scores by trial id, from
            ``AutoImprover.confirm``; the selection is then made on them.
        pruning: The result of ``AutoImprover.prune``.
        confirm_se: The bound used on the confirmation scores.
        guardrails: The run's proposed evaluations (``name``, ``metrics``,
            ``status``, ``reason``, ``fails``: trial id to failed keys).
            Trials failing an active guardrail are not candidates.
        findings: Findings from analysis turns.
        fold_events: Positive samples in each CV fold, for the ``few_events``
            flag; ``None`` raises no flag.
        min_events: The fewest positives per fold without that flag.
        signal: The comparison with chance, from ``signal.json``.

    Examples:
        >>> from pyhealth.autoimprove import Trial
        >>> base = Trial(0, -1, "baseline", "baseline", PipelineConfig("MLP"),
        ...              metric_name="pr_auc", score=0.30)
        >>> build_report([base], metric="pr_auc").sections[0].title
        'Summary'
    """
    space = space or with_xgboost(SearchSpace())
    if isinstance(card, dict):
        card = TaskCard.from_dict(card)
    review = review or {}
    sign = 1 if maximize else -1
    done = [t for t in trials if t.error is None and t.score is not None]
    if not done:
        return Report(title, [Section("Summary", [("p", "No trial finished.")])],
                      {"trials": [_public_trial(t) for t in trials]})
    baseline = next((t for t in done if t.agent == "baseline"), None)
    # gains are shown against the baseline, or the first trial without one
    reference = baseline or done[0]
    cv = bool(reference.fold_scores) and promote_se is not None
    excluded_reasons: dict[int, list[str]] = {}
    for g in guardrails:
        if g.get("status") != "active":
            continue
        for t_id, keys in (g.get("fails") or {}).items():
            if keys:
                excluded_reasons.setdefault(int(t_id), []).extend(keys)
    excluded = set(excluded_reasons)
    admissible = [
        t for t in done if t.accepted is not False and t.trial_id not in excluded
    ]
    pool = admissible or done
    bound = promote_se
    if confirmed:
        by_id = {t.trial_id: t for t in pool}
        confirmed_pool = [
            replace(by_id[i], fold_scores=list(v), score=float(sum(v) / len(v)))
            for i, v in confirmed.items() if i in by_id and v
        ]
        if confirmed_pool:
            pool = confirmed_pool
            bound = max(promote_se or 0.0, confirm_se)
    if cv and one_se:
        selected, top = select_simplest(pool, maximize, bound, space.rung)
    elif cv:
        selected = top = select_trial(pool, maximize, bound)
    else:
        selected = top = max(pool, key=lambda t: sign * t.score)
    chosen = selected  # the rule's pick; pruning may then replace it
    if confirmed:
        by_id = {t.trial_id: t for t in done}
        selected, top = by_id[selected.trial_id], by_id[top.trial_id]
        chosen = selected
        pruned = (pruning or {}).get("pruned_trial")
        if pruned in by_id and pruned not in excluded:
            selected = by_id[pruned]

    def paired(a_scores, b_scores, a_score, b_score):
        """Gain of a over b: (mean, se, folds better, n folds)."""
        if not (a_scores and len(a_scores) == len(b_scores)):
            return sign * (a_score - b_score), None, None, None
        gain, se = paired_gain(a_scores, b_scores, maximize)
        better = sum(sign * (x - y) > FOLD_TIE for x, y in zip(a_scores, b_scores))
        return gain, se, better, len(a_scores)

    notes = list(notes)
    if test and not _same_trial(test.get("best"), selected):
        notes.append(f"The saved test results (test.json) are for "
                     f"{_trial_label(test.get('best'))}, not the selected trial "
                     f"#{selected.trial_id}, so they are left out. Run "
                     "evaluate_on_test again to test the current selection.")
        test = None
    elif test and "top" in test and not _same_trial(test["top"], top):
        notes.append(f"The saved test results compare with "
                     f"{_trial_label(test['top'])}, which is no longer the "
                     "highest-scoring candidate, so that comparison is left out.")
        test = {k: v for k, v in test.items() if k not in ("top", "top_minus_best")}

    def vs(a, b):
        """Gain of a over b on the search folds."""
        return paired(a.fold_scores, b.fold_scores, a.score, b.score)

    def vs_rule(a, b):
        """Gain of a over b on the scores the selection used: confirmation
        scores when both were confirmed, else the search folds."""
        if confirmed and a.trial_id in confirmed and b.trial_id in confirmed:
            ca, cb = confirmed[a.trial_id], confirmed[b.trial_id]
            return paired(ca, cb, sum(ca) / len(ca), sum(cb) / len(cb))
        return vs(a, b)

    gains = {t.trial_id: vs(t, reference) for t in done}
    if cv and not confirmed:
        # the sets the selection chose from, so the report cannot drift from it
        cands, _, close = _one_se_sets(pool, maximize, promote_se, top=top)
        candidates = {reference.trial_id} | {t.trial_id for t in cands}
        near = {t.trial_id for t in close}
    elif cv:
        candidates = {reference.trial_id} | {
            t.trial_id for t in admissible
            if t is not reference and gains[t.trial_id][1] is not None
            and (baseline is None
                 or gains[t.trial_id][0] - promote_se * gains[t.trial_id][1] > 0)
        }

        def within(t):
            """Within one SE of the top on the scores the selection used."""
            if t is top:
                return True
            gap, se = vs_rule(top, t)[:2]
            return se is not None and gap <= se

        near = {t.trial_id for t in admissible if t.trial_id in candidates
                and t.trial_id in confirmed and within(t)}
    else:
        candidates, near = {reference.trial_id}, {top.trial_id} & {reference.trial_id}
    if explanation and explanation.get("trial_id") not in (None, selected.trial_id):
        notes.append(
            f"The saved explanation (explain.json) is for trial "
            f"#{explanation.get('trial_id')}, not the selected trial "
            f"#{selected.trial_id}, so it is left out. Run explain again "
            "for the current selection."
        )
        explanation = None
    ctx = {
        "metric": metric, "sign": sign, "reference": reference, "selected": selected,
        "top": top, "gains": gains, "candidates": candidates, "near": near,
        "space": space, "cv": cv, "promote_se": promote_se, "vs": vs,
        "vs_rule": vs_rule, "chosen": chosen, "confirmed": bool(confirmed),
        "rescored": set(confirmed or ()),
        "pruned_from": (pruning or {}).get("selected")
        if (pruning or {}).get("pruned_trial") == selected.trial_id else None,
        "one_se": one_se, "done": done, "baseline": baseline,
        "start": "start" if baseline else "first trial",
        "bound": bound,
        "by_id": {t.trial_id: t for t in done},
        "excluded_reasons": excluded_reasons,
    }
    suspicious = sorted({n for t in trials for n in getattr(t, "suspicious", ())})
    flags = [
        {**f, "review": review.get(f["id"])}
        for f in flags_for(
            card, explanation, test, suspicious=suspicious,
            features=selected.features, fold_events=fold_events,
            min_events=min_events, signal=signal,
        )
    ]
    sections = [
        _summary(ctx, test, flags, notes),
        _task_section(task, dropped_models or {}, card),
        _model_section(ctx, rule, attribution, test),
    ]
    if selected.config.code:
        sections.append(Section("Generated code", [
            ("p", (f"The selected model was written by the proposer "
                   f"(#{selected.trial_id}, code {selected.config.code_sha}). It was "
                   "trained in its own process and scored on the same folds as every "
                   "other trial.")),
            ("code", selected.config.code),
        ]))
    if guardrails:
        sections.append(_guardrails_section(guardrails, test))
    if findings:
        sections.append(Section("Findings from data analysis", [
            ("p", ("Aggregates of the training split, with groups under 11 "
                   "patients withheld; the proposer's reading of them (hypothesis).")),
            ("list", list(findings)),
        ]))
    if selected.features:
        sections.append(_features_section(ctx, pruning, flags, test))
    if confirmed:
        sections.append(_confirm_section(ctx, confirmed, pruning))
    if explanation:
        sections.append(_decides_section(explanation))
    if test:
        sections.append(_test_section(ctx, test))
    sections.append(_trace_section(ctx, trials, lessons))
    sections.append(_review_section(flags))
    sections.append(_checklist_section(ctx, card, explanation, test, attribution))
    sections.append(Section("How to read this report", [
        ("list", [f"**{k}**: {v}." for k, v in EVIDENCE.items()]),
        ("p", "Scores are cross-validation means over patient-grouped folds of "
              "the training patients unless marked as test. ± is one standard "
              "error of the fold-by-fold difference (a paired SE)." if cv else
              "Scores are on the validation split unless marked as test."),
    ]))
    data = {
        "metric": metric, "maximize": maximize, "rule": rule, "notes": notes,
        "selected": selected.trial_id, "top": top.trial_id,
        "reference": reference.trial_id, "candidates": sorted(candidates),
        "settings": space.explain(selected.config),
        "rung": space.rung(selected.config),
        "verdicts": {t.trial_id: _verdict(t, ctx) for t in trials},
        "single_setting_effects": _single_setting_effects(ctx, done),
        "lessons": [{"text": x, "evidence": "hypothesis",
                     "unverified_numbers": unverified_numbers(x, trials)}
                    for x in lessons],
        "attribution": attribution, "test": test, "task": task,
        "dropped_models": dropped_models or {},
        "card": card.to_dict() if card is not None else None,
        "explanation": explanation, "flags": flags,
        "confirmed": {str(k): v for k, v in (confirmed or {}).items()},
        "pruning": pruning, "signal": signal,
        "guardrails": [dict(g) for g in guardrails],
        "findings": list(findings),
        "trials": [_public_trial(t) for t in trials],
    }
    return Report(title, sections, data)


def _guardrails_section(guardrails: Sequence[dict[str, Any]], test) -> Section:
    rows = []
    for g in guardrails:
        metrics = ", ".join(f"{m} ({d} is better)" for m, d in g["metrics"].items())
        fails = sorted(int(t) for t, keys in (g.get("fails") or {}).items() if keys)
        removed = ", ".join(f"#{t}" for t in fails) if g["status"] == "active" else ""
        rows.append([g["name"], metrics, g["status"], g.get("reason", ""),
                     removed or ("none" if g["status"] == "active" else "")])
    blocks = [
        ("p", ("Evaluations the proposer wrote. An active guardrail removes from the "
               "candidates every trial clearly worse than the baseline on it (fold "
               "by fold, one paired SE); it never replaces the main metric.")),
        ("table", ["evaluation", "metrics", "status", "why", "trials removed"], rows),
    ]
    on_test = (test or {}).get("guardrails")
    if on_test:
        names = [
            k for k in ("best", "baseline", "top", "without_flagged")
            if any(k in v for v in on_test.values() if isinstance(v, dict))
        ]
        table = [
            [key] + [_fmt(v.get(n)) for n in names]
            for key, v in on_test.items()
            if isinstance(v, dict) and "error" not in v
        ]
        errors = [
            f"{key}: {v['error']}" for key, v in on_test.items()
            if isinstance(v, dict) and "error" in v
        ]
        if table:
            blocks.append(("p", "On the test split:"))
            blocks.append(("table", ["guardrail", *names], table))
        if errors:
            blocks.append(("p", "Guardrail errors on test:"))
            blocks.append(("list", errors))
    return Section("Guardrails", blocks)


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    return f"{value:.4f}" if isinstance(value, float) else str(value)


# ----------------------------------------------------------------- sections


def _summary(ctx, test, flags, notes) -> Section:
    sel, ref, metric = ctx["selected"], ctx["reference"], ctx["metric"]
    space = ctx["space"]
    blocks = [("p", f"**Note.** {n}") for n in notes]
    blocks += [("p", f"**No signal?** {f['detail']} *(measured)*")
               for f in flags if f["id"] == "no_signal"]
    blocks += [("p", (f"**Selected: #{sel.trial_id}, "
                     f"{_model_words(sel.config, space)}.** "
                     f"{_score_line(sel, ref, ctx)} *(measured)*"))]
    if test and "best" in test:
        b = test["best"]
        line = f"On the test patients, {metric} was {_ci(b)}"
        if "baseline" in test:
            line += f" against {_ci(test['baseline'])} for the starting pipeline"
            if "difference" in test:
                line += f"; difference {_ci(test['difference'], signed=True)}"
        if not has_intervals(test):
            line += f" ({NO_INTERVALS})"
        blocks.append(("p", line + ". *(measured)*"))
        clinical = b.get("clinical")
        if clinical:
            blocks.append(("p", _clinical_line(clinical) + " *(measured)*"))
    blocks.append(("p", "**Why this model.** " + _why(ctx)))
    open_flags = [f for f in flags if not f.get("review")]
    if flags:
        blocks.append(("p", (f"**Clinical review.** {len(flags)} item(s) flagged for a "
                             f"clinician, {len(open_flags)} still open: see "
                             "*Clinician review*.")))
    return Section("Summary", blocks)


def _task_section(task: str, dropped: dict[str, str], card) -> Section:
    blocks = []
    if card is not None:
        rows = [[name, item["text"], item["rationale"] or "-"]
                for name, item in card.design()]
        if rows:
            blocks += [("p", "**The task's design**, from its task card:"),
                       ("table", ["choice", "what", "why"], rows)]
        if card.features:
            by_group: dict[str, int] = {}
            for info in card.features.values():
                by_group[info.group or "no group"] = by_group.get(
                    info.group or "no group", 0) + 1
            with_direction = sum(1 for i in card.features.values() if i.direction)
            blocks.append(("p", (
                f"**Feature dictionary:** {len(card.features)} features ("
                + ", ".join(f"{g} {n}" for g, n in sorted(by_group.items()))
                + f"); {with_direction} with an expected direction of effect.")))
        if card.notes:
            blocks.append(("p", f"**Notes.** {card.notes}"))
    else:
        blocks.append(("p", ("No task card was given, so the cohort, outcome and "
                             "features have no recorded rationale.")))
    lines = [x.strip().removeprefix("- ") for x in task.splitlines() if x.strip()]
    if lines:
        blocks += [("p", "**Data the search used:**"), ("list", lines)]
    else:
        blocks.append(("p", "No task description was recorded for this run."))
    if dropped:
        blocks.append(("p", ("Models removed before the search because they do "
                             "not run on this data:")))
        blocks.append(("list", [f"{k}: {v}" for k, v in dropped.items()]))
    return Section("Task and data", blocks)


def _model_section(ctx, rule, attribution, test) -> Section:
    sel, top, space, metric = ctx["selected"], ctx["top"], ctx["space"], ctx["metric"]
    blocks = [("p", "The selected model and its settings, in plain words:"),
              ("list", space.explain(sel.config))]
    if rule:
        blocks.append(("p", f"**Selection rule.** {rule}"))
    if ctx["cv"]:
        rows = []
        cands = sorted((t for t in ctx["done"] if t.trial_id in ctx["candidates"]),
                       key=lambda t: -ctx["sign"] * t.score)
        for t in cands:
            gain, se, better, n = ctx["gains"][t.trial_id]
            rows.append([
                f"#{t.trial_id}" + (" (selected)" if t is sel else "")
                + (" (top)" if t is top and t is not sel else ""),
                t.config.model, space.rung(t.config), f"{t.score:.3f}",
                ctx["start"] if t is ctx["reference"] else _pm(gain, se, better, n),
                "yes" if t.trial_id in ctx["near"] else (
                    "not re-scored" if ctx["confirmed"]
                    and t.trial_id not in ctx["rescored"] else "no"),
            ])
        blocks.append(("p", (f"Candidates ({len(cands)} of {len(ctx['gains'])} "
                             "finished trials) *(measured)*:")))
        blocks.append(("table", ["trial", "model", "rung", f"CV {metric}",
                                 f"gain vs {ctx['start']}", "within 1 SE of top"], rows))
        blocks.append(("p", "Ladder rungs: " + "; ".join(
            f"{k} = {v}" for k, v in LADDER.items()) + "."))
    if top is not sel:
        gap, se, better, n = ctx["vs"](top, sel)
        line = (f"**Price of interpretability.** The highest-scoring candidate, "
                f"#{top.trial_id} ({top.config.model}, rung {space.rung(top.config)}), "
                f"scored {_pm(gap, se, better, n)} more in CV")
        if test and "top_minus_best" in test:
            line += (f"; on test the difference was "
                     f"{_ci(test['top_minus_best'], signed=True)}")
        blocks.append(("p", line + ". *(measured)*"))
    if attribution and attribution.get("rows"):
        target = ctx["by_id"].get(attribution.get("trial_id"), sel)
        rows = [[r["setting"], f"{_short(r['from'])} → {_short(r['to'])}",
                 _pm(r["contribution"], r.get("se"), r.get("folds_better"),
                     len(target.fold_scores) or None),
                 f"{r['score_without']:.3f}"]
                for r in attribution["rows"]]
        other = ("" if attribution.get("trial_id") == sel.trial_id
                 else f" (not the selected trial, #{sel.trial_id})")
        blocks.append(("p", (f"**What each change contributed** to #"
                             f"{attribution['trial_id']}{other}, against "
                             f"{attribution['reference']}: each setting was "
                             "reverted alone and the result scored on the same "
                             "folds. *(tested)*")))
        blocks.append(("table", ["setting", "change", f"contribution to {metric}",
                                 "score with it reverted"], rows))
        blocks.append(("p", ("Contributions need not add up to the total gain: "
                             "settings can interact.")))
    elif attribution is not None:
        if sel.config.code:
            blocks.append(("p", (
                "Generated code has no discrete settings to revert, so there "
                "is no per-setting attribution."
            )))
        else:
            blocks.append(("p", (
                f"No setting differs from {attribution.get('reference')}, so "
                "there is nothing to attribute."
            )))
    return Section("The model and why", blocks)


def _trace_section(ctx, trials, lessons) -> Section:
    metric, space = ctx["metric"], ctx["space"]
    blocks = []
    cycles: dict[int, list] = {}
    for t in trials:
        cycles.setdefault(t.cycle, []).append(t)
    timeline = []
    for cycle, ts in sorted(cycles.items()):
        name = "start" if cycle < 0 else f"cycle {cycle}"
        parts = [f"#{t.trial_id} {t.config.model} "
                 + ("failed" if t.error else f"{t.score:.3f}") for t in ts]
        timeline.append(f"{name}: " + ", ".join(parts))
    blocks += [("p", "**Timeline.**"), ("list", timeline)]

    rows = []
    for t in trials:
        parent, diff, how = t.parent, t.change, ""
        if parent is None and t.agent != "baseline":
            # logs written before parents were recorded: infer the nearest
            earlier = [x for x in trials if x.trial_id < t.trial_id]
            nearest = _parent_of(t.config, earlier)
            if nearest is not None:
                parent, how = nearest.trial_id, " (inferred)"
                diff = config_diff(nearest.config, t.config)
        change = ", ".join(f"{k} {v}" for k, v in diff.items()) or "-"
        if t.added:
            verdict = {True: "accepted", False: "not accepted"}.get(t.accepted, "")
            change = (f"+ features {', '.join(t.added)} ({verdict})"
                      + ("" if change == "-" else f"; {change}"))
        elif t.agent in ("incumbent", "pruned"):
            change = (f"{len(t.features)} accepted features" if t.agent == "incumbent"
                      else f"pruned to {len(t.features)} features")
        if parent is not None:
            change = f"from #{parent}{how}: {change}"
        hyp = t.config.rationale or "-"
        expected = t.config.hypothesis.get("expected")
        if expected:
            hyp += f" (expected: {expected})"
        if t.error:
            result = "failed"
        else:
            gain, se, better, n = ctx["gains"][t.trial_id]
            result = f"{t.score:.3f}" + (
                "" if t is ctx["reference"] else f"; {_pm(gain, se, better, n)}")
        rows.append([f"#{t.trial_id}", f"{t.agent} ({t.strategy})", t.config.model,
                     change, hyp, result, _verdict(t, ctx)])
    blocks += [("p", ("**Every trial.** The hypothesis is the proposer's, stated "
                      f"before the trial ran *(hypothesis)*; results are CV {metric} "
                      "and the gain over the start *(measured)*; the verdict is the "
                      "selection rule's.")),
               ("table", ["trial", "agent", "model", "change", "hypothesis",
                          "result", "verdict"], rows)]

    effects = _single_setting_effects(ctx, [t for t in trials if t.error is None])
    worked = [e for e in effects if e["class"] == "helped"]
    hurt = [e for e in effects if e["class"] == "hurt"]
    flat = [e for e in effects if e["class"] == "no clear effect"]
    blocks.append(("p", ("**What worked and what didn't.** Pairs of trials that "
                         "differ in exactly one setting give a controlled "
                         "comparison *(tested)*:")))
    if effects:
        for label, group in (("Helped", worked), ("Hurt", hurt),
                             ("No clear effect", flat)):
            if group:
                blocks.append(("list", [f"{label}: {e['text']}" for e in group[:8]]))
    else:
        blocks.append(("p", "No two finished trials differ in exactly one setting."))
    families = {}
    for trial in ctx["done"]:
        best = families.get(trial.config.model)
        if best is None or ctx["sign"] * trial.score > ctx["sign"] * best.score:
            families[trial.config.model] = trial
    fam = []
    for model, t in sorted(families.items(), key=lambda kv: -ctx["sign"] * kv[1].score):
        gain, se, better, n = ctx["gains"][t.trial_id]
        tail = ("" if t is ctx["reference"]
                else f", {_pm(gain, se, better, n)} vs {ctx['start']}")
        fam.append(f"{model} (rung {space.rung(t.config)}): best #{t.trial_id}, "
                   f"{t.score:.3f}{tail}")
    blocks += [("p", "Best trial of each model *(measured)*:"), ("list", fam)]

    if lessons:
        items = []
        for lesson in lessons:
            bad = unverified_numbers(lesson, trials)
            note = f" — numbers not found in the trials: {', '.join(bad)}" if bad else ""
            items.append(f"{lesson} *(hypothesis{note})*")
        blocks += [("p", "**Lessons** written by the proposer:"), ("list", items)]
    return Section("Reasoning trace", blocks)


def _test_section(ctx, test) -> Section:
    metric = test.get("metric", ctx["metric"])
    names = {"best": "selected", "baseline": "starting pipeline",
             "top": "highest-scoring candidate"}
    present = [(k, n) for k, n in names.items() if k in test]
    # PR-AUC's chance level is about the prevalence, so only there is the
    # ratio a lift.
    lift = metric == "pr_auc"
    rows = []
    for key, name in present:
        r = test[key]
        trial = f"#{r['trial_id']}" if "trial_id" in r else ""
        row = [name, trial, r.get("config", {}).get("model", ""), _ci(r)]
        clinical = r.get("clinical")
        if lift and clinical:
            prev = clinical["prevalence"]
            row.append(f"{r['estimate'] / prev:.1f}×" if prev else "-")
        rows.append(row)
    headers = ["config", "trial", "model", f"test {metric}"]
    if lift and any(test[k].get("clinical") for k, _ in present):
        headers.append("lift over prevalence")
    scored = ("Each config was retrained on all training patients and scored "
              "once on the test patients; ")
    scored += ("intervals are patient-level bootstrap 95% CIs." if has_intervals(test)
               else f"{NO_INTERVALS}, so treat small differences as unconfirmed.")
    blocks = [("p", scored + " *(measured)*"), ("table", headers, rows)]
    diffs = []
    if "difference" in test:
        diffs.append(f"selected − starting pipeline: "
                     f"{_ci(test['difference'], signed=True)}")
    elif "best" in test and "baseline" in test:
        gain = test["best"]["estimate"] - test["baseline"]["estimate"]
        diffs.append(f"selected − starting pipeline: {gain:+.3f} (no interval)")
    if "top_minus_best" in test:
        diffs.append(f"highest-scoring − selected: "
                     f"{_ci(test['top_minus_best'], signed=True)}")
    if diffs:
        blocks += [("p", "Paired differences on the same test patients:"),
                   ("list", diffs)]
    clinical = {k: test[k]["clinical"] for k, _ in present if test[k].get("clinical")}
    if "best" not in clinical:  # not a binary task: only the comparison
        return Section("Test comparison", blocks)
    sel = clinical["best"]
    n_text = f"{sel['n']}" if sel["n"] is not None else "a withheld number of"
    prev_text = (f"prevalence {sel['prevalence']:.1%}" if sel["prevalence"] is not None
                 else "fewer than 11 patients with or without the event, so the "
                      "prevalence, alert, calibration-bin and net-benefit results "
                      "are withheld")
    blocks.append(("p", f"Test set: {n_text} patients, {prev_text}."))
    cal_rows = []
    for key, name in present:
        if key in clinical:
            c = clinical[key]["calibration"]
            cal_rows.append([name, f"{c.get('oe_ratio', float('nan')):.2f}",
                             f"{c.get('calibration_slope', float('nan')):.2f}",
                             f"{c.get('calibration_intercept', float('nan')):+.2f}",
                             f"{c.get('brier', float('nan')):.3f}"])
    blocks += [("p", ("**Calibration**: observed / expected events (ideal 1), "
                      "slope (ideal 1; below 1 means predictions are too "
                      "extreme) and intercept (ideal 0). *(measured)*")),
               ("table", ["config", "observed / expected", "slope", "intercept",
                          "Brier"], cal_rows)]
    if sel["calibration_bins"]:
        blocks.append(("table", ["predicted risk (bin mean)", "observed rate",
                                 "test patients"],
                       [[f"{b['mean_predicted']:.1%}", f"{b['observed']:.1%}",
                         b["n"]] for b in sel["calibration_bins"]]))
    alert_rows = []
    for label, a in sel["alerts"].items():
        if a.get("suppressed"):
            alert_rows.append([label, "withheld (a count below 11)", "-", "-", "-"])
            continue
        base = clinical.get("baseline", {}).get("alerts", {}).get(label, {})
        tail = (f" (start: {base['sensitivity']:.0%})"
                if base and not base.get("suppressed") else "")
        alert_rows.append([label, a["n_flagged"], f"{a['sensitivity']:.0%}{tail}",
                           f"{a['ppv']:.0%}", f"{a['nne']:.1f}"])
    if alert_rows:
        blocks += [("p", ("**Acting on the highest risks**: flag the top share of "
                          "test samples by predicted risk. Sensitivity is the share "
                          "of all events caught, PPV the share of flags that are "
                          "events, and NNE the flags per event caught. A row is "
                          "withheld when the flags, events caught or false alarms "
                          "number fewer than 11 patients. *(measured)*")),
                   ("table", ["flag", "samples flagged", "sensitivity", "PPV", "NNE"],
                    alert_rows)]
    nb_rows = []
    base_nb = {r["threshold"]: r for r in clinical.get("baseline", {}).get(
        "net_benefit", [])}
    def nb_cell(row) -> str:
        if row is None:
            return "-"
        return "withheld" if row.get("suppressed") else f"{row['model']:+.4f}"

    for r in sel["net_benefit"]:
        nb_rows.append([f"{r['threshold']:.1%}", nb_cell(r),
                        nb_cell(base_nb.get(r["threshold"])),
                        f"{r['treat_all']:+.4f}"])
    if nb_rows:
        blocks += [("p", ("**Net benefit** at risk thresholds where one might act "
                          "(decision curve): true positives per patient minus false "
                          "positives weighted by the threshold odds. Acting on no one "
                          "scores 0. It takes predicted risks at face value, so a model "
                          "whose risks are inflated (observed / expected well below 1) "
                          "acts on too many patients at each threshold; compare after "
                          "recalibration. A value is withheld when the true or false "
                          "positives number fewer than 11 patients. *(measured)*")),
                   ("table", ["threshold", "selected", "starting pipeline",
                              "act on everyone"], nb_rows)]
    sub_rows, gaps = [], []
    for attribute, sub in sel["subgroups"].items():
        for value, r in sub["groups"].items():
            sub_rows.append([
                attribute, value,
                r["n"] if r["n"] is not None else "withheld",
                r["positives"] if r["positives"] is not None else "withheld",
                f"{r['roc_auc']:.3f}" if "roc_auc" in r else "too few events",
                f"{r['pr_auc']:.3f}" if "pr_auc" in r else "-",
                f"{r['oe_ratio']:.2f}" if "oe_ratio" in r else "-",
            ])
        for metric_name, gap in sub["max_gap"].items():
            gaps.append(f"{attribute}: largest {metric_name} gap {gap:.3f}")
    if sub_rows:
        blocks += [("p", ("**Subgroups** (counts are patients). A group's counts are "
                          "withheld when it has fewer than 11 patients with or "
                          "without the event; if only one group would be, the next "
                          "smallest is withheld too, so no count can be found by "
                          "subtraction. *(measured)*")),
                   ("table", ["attribute", "group", "n", "events", "ROC-AUC",
                              "PR-AUC", "observed / expected"], sub_rows)]
        if gaps:
            blocks.append(("list", gaps))
    return Section("Performance in clinical terms", blocks)


def _features_section(ctx, pruning, flags, test) -> Section:
    sel = ctx["selected"]
    contribution = {}
    for row in (pruning or {}).get("ablation", []):
        for name in row["features"]:
            contribution[name] = _pm(row["contribution"], row["se"])
    open_flags = {f["id"].partition(":")[2] for f in flags
                  if f["id"].partition(":")[0] in ("direction", "no_rationale",
                                                   "suspicion")
                  and (f.get("review") or {}).get("decision") != "approved"}
    rows = []
    for spec in sel.features:
        name = spec["name"]
        rows.append([name, spec.get("definition", "-"), spec.get("rationale", "-") or "-",
                     _direction(spec.get("direction", "")),
                     ", ".join(spec.get("citations") or []) or "-",
                     contribution.get(name, "-"),
                     "held for review" if name in open_flags else "in the model"])
    blocks = [
        ("p", (f"The selected model uses {len(sel.features)} engineered feature(s) "
               "beyond the task's own inputs. Each definition is generated from the "
               "feature's spec, so it states exactly what was computed; the "
               "rationale and expected direction were given when it was proposed "
               "*(hypothesis)*; the contribution is what its group added on the "
               "confirmation folds *(tested)*.")),
        ("table", ["feature", "definition", "rationale", "expected", "citations",
                   "contribution", "status"], rows),
    ]
    held = (test or {}).get("held_back")
    if held and "without_flagged" in (test or {}):
        blocks.append(("p", (f"{', '.join(held)} await a clinician's approval. "
                             "The headline test result uses them; for comparison, "
                             "the selection without them scores test "
                             f"{test.get('metric', ctx['metric'])} "
                             f"{_ci(test['without_flagged'])}.")))
    return Section("Features", blocks)


def _confirm_section(ctx, confirmed, pruning) -> Section:
    sign, ref = ctx["sign"], ctx["reference"]
    by_id = {t.trial_id: t for t in ctx["done"]}
    ref_scores = confirmed.get(ref.trial_id)
    rows = []
    for trial_id, scores in sorted(confirmed.items(),
                                   key=lambda kv: -sign * sum(kv[1]) / len(kv[1])):
        t = by_id.get(trial_id)
        if t is None:
            continue
        mean = sum(scores) / len(scores)
        gain = "start"
        if t is not ref and ref_scores:
            from .selection import paired_gain

            g, se = paired_gain(scores, ref_scores, sign > 0)
            gain = _pm(g, se)
        rows.append([f"#{trial_id}" + (" (selected)" if t is ctx["selected"] else ""),
                     t.config.model, len(t.features), f"{t.score:.3f}",
                     f"{mean:.3f}", gain])
    blocks = [
        ("p", ("**Confirmation.** The leading candidates were scored again on new "
               "folds with several training seeds, and the selection was made on "
               "these scores. Candidates picked among many on the same folds are "
               "partly lucky; this removes part of that luck before the test. "
               "*(tested)*")),
        ("table", ["trial", "model", "features", "search CV", "confirmed CV",
                   "confirmed gain vs start"], rows),
    ]
    if pruning and pruning.get("ablation"):
        blocks.append(("p", ("**What each feature group added** to the selection "
                             "(removed one at a time, confirmation folds) "
                             "*(tested)*:")))
        blocks.append(("table", ["features", "added by", "contribution"], [
            [", ".join(r["features"]), f"#{r['trial_id']}" if r["trial_id"] >= 0 else "-",
             _pm(r["contribution"], r["se"])] for r in pruning["ablation"]]))
        if pruning.get("dropped"):
            blocks.append(("p", "**Pruned:** " + "; ".join(
                ", ".join(g) for g in pruning["dropped"])
                + " cost less than one SE to remove, so they were dropped."))
    return Section("Confirmation", blocks)


def _decides_section(explanation) -> Section:
    blocks = [("p", (f"How the selected model (#{explanation.get('trial_id')}) "
                     f"weighs its inputs, from {explanation['method']} on "
                     f"{explanation['n_samples']} training samples. Contributions "
                     "are on the log-odds scale. *(measured)*"))]
    if explanation["groups"]:
        blocks.append(("table", ["clinical factor group", "share of importance"],
                       [[g["group"], f"{g['share']:.0%}"]
                        for g in explanation["groups"]]))
    rows, shapes = [], []
    for i, f in enumerate(explanation["features"], 1):
        rows.append([i, f["name"], f["meaning"] or "-", f["group"] or "-",
                     f"{f['share']:.1%}", _direction(f["learned"]),
                     _direction(f["expected"]), f["check"]])
        if f["bins"]:
            shapes.append(f"{f['name']}: " + "; ".join(
                f"{b['label']}: {b['effect']:+.2f}" for b in f["bins"]))
    if rows:
        blocks += [("p", ("**Top features**, with the direction the model learned "
                          "and the direction the task card expects:")),
                   ("table", ["#", "feature", "meaning", "group", "importance",
                              "learned", "expected", "check"], rows)]
    if shapes:
        blocks += [("p", ("**Effect shapes**: mean contribution by value bin; every "
                          "bin holds at least 11 patients and its cut points are "
                          "midpoints, not patient values.")),
                   ("list", shapes)]
    stability = explanation.get("stability")
    if stability and stability.get("mean_shared") is not None:
        blocks.append(("p", (f"**Stability:** across {stability['models']} fold "
                             f"models, on average {stability['mean_shared']:.1f} of "
                             f"the top {stability['k']} features are shared (at "
                             f"least {stability['min_shared']}). *(tested)*")))
    if explanation.get("skipped"):
        blocks.append(("p", "Not attributed per column: " + ", ".join(
            f"{k} ({v})" for k, v in explanation["skipped"].items()) + "."))
    return Section("How it decides", blocks)


def _review_section(flags) -> Section:
    if not flags:
        return Section("Clinician review", [("p", "Nothing was flagged.")])
    rows = []
    for f in flags:
        r = f.get("review")
        status = (f"{r['decision']} by {r['reviewer']} on {r['date']}"
                  + (f": {r['note']}" if r.get("note") else "")) if r else "open"
        rows.append([f["id"], f["detail"], status])
    return Section("Clinician review", [
        ("p", ("Items a clinician should decide on before the model is used. "
               "Record decisions with ``AutoImprover.approve``.")),
        ("table", ["flag", "why", "decision"], rows),
    ])


def _checklist_section(ctx, card, explanation, test, attribution) -> Section:
    clinical = (test or {}).get("best", {}).get("clinical")
    subgroups = bool(clinical and clinical.get("subgroups"))
    missing = "not covered"
    # evaluate_on_test ran, but on a task without intervals or clinical metrics
    not_binary = bool(test) and not has_intervals(test)
    hint_test = "run evaluate_on_test"

    def where(ok, text, hint):
        return text if ok else f"{missing}: {hint}"

    rows = [
        ("Data source and setting", where(card is not None, "Task and data",
                                          "give a task card")),
        ("Eligibility of participants", where(
            card is not None and bool(card.population["text"]),
            "Task and data: population and exclusions", "give a task card")),
        ("Outcome: definition and timing", where(
            card is not None and bool(card.outcome["text"]),
            "Task and data: outcome, prediction time, horizon", "give a task card")),
        ("Predictors: definition and timing", where(
            card is not None and bool(card.features),
            "Task and data: feature dictionary", "add features to the task card")),
        ("Sample size and number of events", "Task and data: data the search used"),
        ("Handling of missing data", where(
            card is not None and bool(card.notes), "Task and data: notes",
            "describe it in the task card notes")),
        ("Model type, predictor selection and tuning",
         "The model and why; Reasoning trace"),
        ("Internal validation", "patient-grouped cross-validation (The model and why)"
         if ctx["cv"] else "validation split"),
        ("Class imbalance", "The model and why: settings in plain words"),
        ("Model specification", "The model and why" + (
            ", with the attribution of each setting" if attribution else "")),
        ("Discrimination and calibration, with uncertainty", where(
            bool(clinical), "Performance in clinical terms",
            "intervals and calibration need a binary task"
            if not_binary else hint_test)),
        ("Clinical utility", where(bool(clinical), "Performance in clinical terms: "
                                   "alerts and net benefit",
                                   "alerts and net benefit need a binary task"
                                   if not_binary else hint_test)),
        ("Fairness: performance in subgroups", where(
            subgroups, "Performance in clinical terms: subgroups",
            "pass subgroups to evaluate_on_test")),
        ("Interpretability: what drives predictions", where(
            bool(explanation), "How it decides",
            "not supported for generated code"
            if ctx["selected"].config.code else "run explain")),
        ("Limitations, ethics, open science, patient and public involvement",
         f"{missing}: for the authors"),
    ]
    return Section("Reporting checklist", [
        ("p", ("Where this report covers the main items of the TRIPOD+AI "
               "reporting guideline for prediction models (Collins et al., BMJ "
               "2024). Item names are paraphrased; check the published checklist "
               "for the full items.")),
        ("table", ["item", "where"], [list(r) for r in rows]),
    ])


def flags_for(
    card, explanation, test, suspicious=(), features=(), fold_events=None,
    min_events=10, signal=None,
) -> list[dict[str, str]]:
    """Items for clinician review, from the task card, explanation and test.

    Engineered features are also flagged when they have no clinical
    rationale (proposed by random search) or were ``suspicious``: alone they
    predicted the outcome almost perfectly, which usually means leakage.
    ``features`` are the selection's engineered specs; those without a
    rationale are flagged whether or not ``explanation`` is given.
    ``signal`` is the comparison with chance
    (:func:`~pyhealth.autoimprove.evaluation.selection.signal_check`); a run whose
    baseline or selection does not beat chance gets a ``no_signal`` flag.

    Examples:
        >>> [f["id"] for f in flags_for(None, None, None)]
        ['no_task_card']
        >>> spec = {"name": "count_90d__visits", "rationale": "none: random"}
        >>> [f["id"] for f in flags_for(None, None, None, features=[spec])]
        ['no_task_card', 'no_rationale:count_90d__visits']
        >>> [f["id"] for f in flags_for(None, None, None, fold_events=[7, 6, 7])]
        ['no_task_card', 'few_events']
        >>> weak = {"no_signal": True, "detail": "The baseline is not above chance."}
        >>> [f["id"] for f in flags_for(None, None, None, signal=weak)]
        ['no_signal', 'no_task_card']
    """
    out = []
    if signal and signal.get("no_signal"):
        out.append({"id": "no_signal", "kind": "signal", "detail": signal["detail"]})
    if card is None:
        out.append({"id": "no_task_card", "kind": "task",
                    "detail": "No task card: the cohort, outcome and features have "
                              "no recorded clinical rationale."})
    if fold_events and min(fold_events) < min_events:
        out.append({"id": "few_events", "kind": "data",
                    "detail": f"The cross-validation folds have "
                              f"{', '.join(map(str, fold_events))} positive "
                              f"samples (fewer than {min_events} per fold), so one "
                              "lucky fold can carry a trial's whole gain. Fewer "
                              "folds do not fix this; treat the search's gains as "
                              "unconfirmed and confirm them on more events."})
    for f in (explanation or {}).get("features", []):
        if f["check"] == "opposite":
            out.append({
                "id": f"direction:{f['name']}", "kind": "direction",
                "detail": (f"{f['name']}: learned {_direction(f['learned'])}, "
                           f"expected {_direction(f['expected'])}. Possible causes: "
                           "a wrong expectation, confounding by indication, overlap "
                           "with a related feature (e.g. the lowest and highest "
                           "value of one measure), a coding artifact, a data error "
                           "or leakage."),
            })
        elif f.get("engineered") and str(f.get("rationale", "")).startswith("none"):
            out.append({"id": f"no_rationale:{f['name']}", "kind": "rationale",
                        "detail": f"{f['name']} was proposed without a clinical "
                                  "rationale (random search); keep it only if a "
                                  "clinician can justify it."})
        elif card is not None and not f["in_card"]:
            out.append({"id": f"no_rationale:{f['name']}", "kind": "rationale",
                        "detail": f"{f['name']} is a top feature with no entry in "
                                  "the task card's dictionary."})
    # The selection's engineered features without a rationale are flagged
    # even when explain() has not run, so the review gate holds them back.
    seen = {f["id"] for f in out}
    for spec in features:
        flag_id = f"no_rationale:{spec['name']}"
        if (str(spec.get("rationale", "")).startswith("none")
                and flag_id not in seen):
            seen.add(flag_id)
            out.append({"id": flag_id, "kind": "rationale",
                        "detail": f"{spec['name']} was proposed without a clinical "
                                  "rationale (random search); keep it only if a "
                                  "clinician can justify it."})
    for name in suspicious:
        out.append({"id": f"suspicion:{name}", "kind": "leakage",
                    "detail": f"{name} alone predicts the outcome almost perfectly: "
                              "check that it cannot see the outcome."})
    clinical = (test or {}).get("best", {}).get("clinical")
    if clinical:
        cal = clinical["calibration"]
        slope, oe = cal.get("calibration_slope"), cal.get("oe_ratio")
        known = [x for x in (slope, oe) if x is not None and math.isfinite(x)]
        if any(not 0.8 <= x <= 1.25 for x in known):
            def fmt(x) -> str:
                return f"{x:.2f}" if x is not None and math.isfinite(x) else "n/a"

            out.append({"id": "calibration", "kind": "calibration",
                        "detail": (f"Calibration slope {fmt(slope)}, observed / "
                                   f"expected {fmt(oe)}: recalibrate before reading "
                                   "predictions as risks.")})
        for attribute, sub in clinical.get("subgroups", {}).items():
            gap = sub["max_gap"].get("roc_auc")
            if gap is not None and math.isfinite(gap) and gap >= 0.1:
                out.append({"id": f"subgroup_gap:{attribute}", "kind": "fairness",
                            "detail": f"ROC-AUC differs by {gap:.2f} between "
                                      f"{attribute} groups."})
    return out


def _clinical_line(clinical) -> str:
    parts = []
    alert = clinical["alerts"].get("top 10%")
    if alert and not alert.get("suppressed"):
        parts.append(f"Flagging the top 10% of test samples by risk would catch "
                     f"{alert['sensitivity']:.0%} of events, with {alert['ppv']:.0%} "
                     f"of flags being events")
    cal = clinical["calibration"]
    if "oe_ratio" in cal:
        parts.append(f"observed / expected events {cal['oe_ratio']:.2f}, "
                     f"calibration slope {cal.get('calibration_slope', float('nan')):.2f}")
    return "; ".join(parts) + "." if parts else ""


def _direction(code) -> str:
    if code is None:
        return "-"
    words = {"+": "higher → more risk", "-": "higher → less risk",
             "u": "U-shaped", "": "none", "flat": "flat"}
    return words.get(code, DIRECTIONS.get(code, str(code)))


# ------------------------------------------------------------------ helpers


def _why(ctx) -> str:
    sel, top, ref, space = ctx["selected"], ctx["top"], ctx["reference"], ctx["space"]
    if not ctx["cv"]:
        return "It has the best score; this run has no fold scores to test consistency."
    rung = space.rung(sel.config)
    words = f"rung {rung}: {LADDER.get(rung, '')}"
    n = len(ctx["candidates"])
    if ctx["baseline"] is None:
        lead = ("There is no starting pipeline to compare with, so every trial "
                "was a candidate.")
        if sel is top:
            return f"{lead} It has the best score of the {n} ({words}). *(measured)*"
        gap, se, better, k = ctx["vs"](top, sel)
        return (f"{lead} It is the most interpretable trial ({words}) whose score "
                f"is within one standard error of the best, #{top.trial_id}: "
                f"{_pm(gap, se, better, k)}. *(measured)*")
    if sel is ref:
        passed = len(ctx["candidates"]) - 1
        if ctx["confirmed"] and passed:
            def kept_gain(t) -> bool:
                gain, se = ctx["vs_rule"](t, ref)[:2]
                return se is not None and gain - ctx["bound"] * se > 0

            kept = [t for t in ctx["done"] if t is not ref
                    and t.trial_id in ctx["candidates"]
                    and t.trial_id in ctx["rescored"] and kept_gain(t)]
            if kept and ctx["one_se"]:
                return (f"{len(kept)} trial(s) kept a gain of {ctx['bound']:g} "
                        "standard errors on the confirmation folds, but the starting "
                        "pipeline is simpler and scores within one standard error of "
                        f"the best, #{top.trial_id}, so the one-SE rule keeps it "
                        "(see *Confirmation*). *(measured)*")
            if not kept:
                return (f"{passed} trial(s) beat the starting pipeline on the search "
                        f"folds, but none kept a gain of {ctx['bound']:g} standard "
                        "errors on the confirmation folds (see *Confirmation*), so "
                        "it stays selected. *(measured)*")
        if passed:
            rule = ("it is simpler and scores within one standard error of the "
                    "best of them" if ctx["one_se"] else
                    "the selection rule kept it")
            return (f"{passed} trial(s) cleared the search bound over the starting "
                    f"pipeline, but it stays selected: {rule}. *(measured)*")
        return ("No trial beat the starting pipeline consistently across folds, so "
                "it stays selected. *(measured)*")
    if not ctx["one_se"]:
        return (f"Of the {n} candidates, its gain over the starting pipeline has "
                f"the highest lower bound (mean minus standard error), so it is "
                f"the most consistent improvement ({words}). *(measured)*")
    if sel is top:
        tail = ("" if n <= 2 else
                " No simpler candidate scored within one standard error of it.")
        return (f"It beat the starting pipeline consistently across folds and has "
                f"the highest score of the {n} candidates ({words}).{tail} "
                "*(measured)*")
    chosen = ctx["chosen"]
    on = " on the confirmation folds" if ctx["confirmed"] else ""
    if chosen is top:
        text = f"It had the highest score{on} ({words})."
    else:
        gap, se, better, k = ctx["vs_rule"](top, chosen)
        name = "It" if chosen is sel else f"#{chosen.trial_id}"
        text = (f"{name} scored within one standard error of the highest-scoring "
                f"candidate, #{top.trial_id} ({top.config.model}, rung "
                f"{space.rung(top.config)}){on}, and {_simpler(chosen, top, space)}. "
                f"Choosing it costs {_pm(gap, se, better, k)}, which is within noise.")
    if chosen is not sel:
        text += (f" Pruning then removed features it did not need, leaving "
                 f"#{sel.trial_id} with {len(sel.features)} engineered feature(s) "
                 "(see *Confirmation*).")
    elif ctx["pruned_from"] is not None:
        text += (f" It is #{ctx['pruned_from']} after pruning removed the features "
                 "it did not need (see *Confirmation*).")
    return text + " *(measured)*"


def _simpler(a, b, space) -> str:
    """Why the one-SE rule preferred ``a`` to ``b``, as a verb phrase."""
    ra, rb = space.rung(a.config), space.rung(b.config)
    if ra != rb:
        return f"is simpler (rung {ra} vs {rb})"
    if len(a.features) != len(b.features):
        return f"uses fewer engineered features ({len(a.features)} vs {len(b.features)})"
    return "scores higher on the same rung"


def _brief_error(t) -> str:
    """A failed trial's error without the message, which can quote a raw value."""
    # trials saved before error_brief existed: the exception type only
    return getattr(t, "error_brief", None) or t.error.split(":")[0]


def _public_trial(t) -> dict[str, Any]:
    """The trial for a shared report: the error in its brief form."""
    data = t.to_dict()
    if t.error:
        data["error"] = _brief_error(t)
    return data


def _same_trial(entry: Any, trial) -> bool:
    """Whether a saved result (with ``trial_id`` or ``config``) is for ``trial``."""
    if not isinstance(entry, dict):
        return False
    if "trial_id" in entry:
        return entry["trial_id"] == trial.trial_id
    return entry.get("config") == trial.config.to_dict()


def _trial_label(entry: Any) -> str:
    if isinstance(entry, dict) and "trial_id" in entry:
        return f"trial #{entry['trial_id']}"
    return "a different trial"


def _verdict(t, ctx) -> str:
    if t.error:
        return "failed: " + _brief_error(t)[:120]
    sel, top = ctx["selected"], ctx["top"]
    if t is sel:
        return "selected"
    if not ctx["cv"]:
        return f"lower score than #{sel.trial_id}"
    if t is ctx["baseline"]:
        return "starting pipeline; trials that beat it consistently replace it"
    gain, se, _, _ = ctx["gains"][t.trial_id]
    space = ctx["space"]
    chosen = ctx["chosen"]
    if t is chosen:
        return f"chosen by the selection rule, then pruned to #{sel.trial_id}"
    if t.trial_id == ctx["pruned_from"]:
        return f"pruned to #{sel.trial_id}, the selection"
    if t.trial_id in ctx.get("excluded_reasons", {}):
        keys = ", ".join(sorted(set(ctx["excluded_reasons"][t.trial_id])))
        return f"excluded by active guardrail(s): {keys}"
    if t.accepted is False:
        return "feature trial not accepted"
    if t.trial_id in ctx["candidates"]:
        if t is top:
            return (f"highest score, but #{chosen.trial_id} is within one SE and "
                    f"{_simpler(chosen, t, space)}")
        if t.trial_id in ctx["near"]:
            return (f"within one SE of the top, but #{chosen.trial_id} is simpler, "
                    "uses fewer features or scores higher on the same rung")
        return (("beat the start, but " if ctx["baseline"] else "")
                + f"more than one SE below the top candidate #{top.trial_id}")
    if se is None or gain <= 0:
        return f"no gain over the start ({_signed(gain)})"
    bound = gain - (ctx["promote_se"] or 1.0) * se
    return (f"gain {_signed(gain)} is not consistent across folds (lower bound "
            f"{_signed(bound)} is not above 0)")


def _single_setting_effects(ctx, done) -> list[dict[str, Any]]:
    """Effects of single-setting changes between pairs of trials, clearest first."""
    out = []
    for a, b in combinations(sorted(done, key=lambda t: t.trial_id), 2):
        if a.config.code or b.config.code:
            continue
        if a.config.model != b.config.model or a.features != b.features:
            continue
        diff = config_diff(a.config, b.config)
        if len(diff) != 1:
            continue
        setting, change = next(iter(diff.items()))
        gain, se, better, n = ctx["vs"](b, a)
        if se is None:
            continue
        cls = ("helped" if gain - se > 0 else "hurt" if gain + se < 0
               else "no clear effect")
        out.append({
            "setting": setting, "change": change, "from": a.trial_id,
            "to": b.trial_id, "model": a.config.model, "gain": gain, "se": se,
            "folds_better": better, "class": cls,
            "text": (f"{a.config.model} {setting} {change} (#{a.trial_id} → "
                     f"#{b.trial_id}): {_pm(gain, se, better, n)}"),
        })
    return sorted(out, key=lambda e: -abs(e["gain"]) / max(e["se"], 1e-9))


def unverified_numbers(text: str, trials: Sequence[Any]) -> list[str]:
    """Decimal numbers in ``text`` that match no value in the trials.

    A number matches if some score, fold score, metric, config value, run
    time, or difference between two trials' scores equals it at the
    precision it is written with. Use it to check that an LLM's statement
    quotes the log correctly.

    Examples:
        >>> from pyhealth.autoimprove import PipelineConfig, Trial
        >>> t = [Trial(0, 0, "a", "explore", PipelineConfig("MLP"), score=0.2950),
        ...      Trial(1, 0, "a", "explore", PipelineConfig("MLP"), score=0.2445)]
        >>> unverified_numbers("#0 scored 0.295, #1 0.244 (-0.051); not 0.31", t)
        ['0.31']
    """
    known: list[float] = []
    scores = []
    for t in trials:
        values = [t.score, t.seconds, *t.fold_scores, *t.metrics.values(),
                  *t.config.model_params.values(), *t.config.train_params.values()]
        for v in values:
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                known.append(float(v))
        if t.score is not None:
            scores.append(float(t.score))
    known += [a - b for a in scores for b in scores if a != b]
    out = []
    for raw in re.findall(r"(?<![\w.])[-+]?\d*\.\d+", text):
        value = float(raw)
        decimals = len(raw.split(".")[1])
        tol = 0.5 * 10 ** -decimals + 1e-12
        if not any(abs(value - k) <= tol or abs(abs(value) - abs(k)) <= tol
                   for k in known):
            out.append(raw)
    return out


def _model_words(config: PipelineConfig, space: SearchSpace) -> str:
    spec = space.models.get(config.model)
    if spec is None or not spec.description:
        return config.model
    return f"{config.model} ({spec.description})"


def _score_line(t, ref, ctx) -> str:
    metric = ctx["metric"]
    if t is ref:
        return f"CV {metric} {t.score:.3f}."
    gain, se, better, n = ctx["gains"][t.trial_id]
    against = ("the starting pipeline" if ctx["baseline"]
               else f"the first trial, #{ref.trial_id}")
    return (f"CV {metric} {t.score:.3f} against {ref.score:.3f} for {against}: "
            f"{_pm(gain, se, better, n)}.")


def _pm(gain, se, better=None, n=None) -> str:
    text = _signed(gain)
    if se is not None:
        text += f" ± {se:.3f}"
    if better is not None and n:
        text += f" (better in {better}/{n} folds)"
    return text


def _signed(value) -> str:
    return f"{value:+.3f}"


NO_INTERVALS = ("point estimates without confidence intervals: bootstrap intervals "
                "are computed for binary tasks only")


def has_intervals(test: dict[str, Any] | None) -> bool:
    """Whether an ``evaluate_on_test`` result holds confidence intervals.

    Binary tasks get patient-level bootstrap intervals; other label types
    get the metric's value only, and the report must not promise more.

    Examples:
        >>> has_intervals({"best": {"estimate": 0.3, "lower": 0.2, "upper": 0.4}})
        True
        >>> has_intervals({"metric": "f1_macro", "best": {"estimate": 0.15}})
        False
    """
    return any(isinstance(r, dict) and r.get("lower") is not None
               for r in (test or {}).values())


def _ci(r: dict[str, Any], signed: bool = False) -> str:
    fmt = (lambda v: f"{v:+.3f}") if signed else (lambda v: f"{v:.3f}")
    text = fmt(r["estimate"])
    if r.get("lower") is not None and r.get("upper") is not None:
        text += f" [{fmt(r['lower'])}, {fmt(r['upper'])}]"
    return text


def _inline(text: str) -> str:
    """Escapes text and renders **bold** and *italic*."""
    text = html.escape(str(text))
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    return re.sub(r"\*(.+?)\*", r"<em>\1</em>", text)


_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{ --ink: #1d2730; --muted: #5b6b78; --rule: #d8e0e6; --bg: #ffffff;
  --head: #f3f6f8; --accent: #0b6e69; }}


@media (prefers-color-scheme: dark) {{ :root {{ --ink: #e2e9ee; --muted: #9fb0bc;
  --rule: #2c3a44; --bg: #121a20; --head: #1a252d; --accent: #4cc3bb; }} }}
body {{ margin: 0 auto; max-width: 1080px; padding: 32px 16px 64px;
  font: 15px/1.55 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
  color: var(--ink); background: var(--bg); }}
h1 {{ font-size: 26px; margin: 0 0 8px; }}
h2 {{ font-size: 19px; margin-top: 36px; padding-top: 14px;
  border-top: 1px solid var(--rule); color: var(--accent); }}
p, li {{ max-width: 80ch; }}
em {{ color: var(--muted); }}
.table {{ overflow-x: auto; margin: 12px 0; border: 1px solid var(--rule);
  border-radius: 4px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13.5px; }}
th, td {{ text-align: left; vertical-align: top; padding: 6px 10px;
  border-bottom: 1px solid var(--rule); }}
th {{ background: var(--head); font-weight: 600; white-space: nowrap; }}
tr:last-child td {{ border-bottom: 0; }}
</style></head>
<body>
{body}
</body></html>
"""


def flags(state) -> list[dict[str, Any]]:
    """Items a clinician should decide on before the model is used.

    Backs :meth:`~pyhealth.autoimprove.AutoImprover.flags`; see there.
    ``state`` is the run's :class:`RunState`.

    Examples:
        >>> [f["id"] for f in flags(improver.state)]  # doctest: +SKIP
    """
    review = state.store.read_json("review.json") or {}
    best = state.result().best
    suspicious = sorted({name for t in state.trials for name in t.suspicious
                         if best is not None and name in {
                             s["name"] for s in best.features}})
    return [
        {**flag, "review": review.get(flag["id"])}
        for flag in flags_for(state.task_card, state.store.read_json("explain.json"),
                              state.store.read_json("test.json"), suspicious,
                              features=best.features if best else (),
                              fold_events=state._fold_events(),
                              min_events=state.min_events_per_fold,
                              signal=state.store.read_json("signal.json"))
    ]


def held_back(state, best: Trial | None) -> set[str]:
    """Engineered features of the selection with an open review flag.

    Examples:
        >>> held_back(improver.state, improver.result().best)  # doctest: +SKIP
        {'count_90d__visits'}
    """
    if best is None or not best.features:
        return set()
    names = {s["name"] for s in best.features}
    held = set()
    for flag in flags(state):
        kind, _, name = flag["id"].partition(":")
        if (kind in ("direction", "no_rationale", "suspicion") and name in names
                and (flag.get("review") or {}).get("decision") != "approved"):
            held.add(name)
    return held


def approve(
    state,
    flag_id: str,
    reviewer: str,
    note: str = "",
    decision: str = "approved",
) -> dict[str, Any]:
    """Records a clinician's decision on a flag in ``review.json``.

    Backs :meth:`~pyhealth.autoimprove.AutoImprover.approve`; see there.
    ``state`` is the run's :class:`RunState`.

    Examples:
        >>> approve(improver.state, "direction:spo2_min", "Dr. A", "known artifact")  # doctest: +SKIP
    """
    if not state.run_dir:
        raise ValueError("approve needs a run_dir to record the decision")
    if decision not in ("approved", "rejected"):
        raise ValueError("decision must be 'approved' or 'rejected'")
    known = {flag["id"] for flag in flags(state)}
    if flag_id not in known:
        raise ValueError(f"no flag {flag_id!r}; current flags: {sorted(known)}")
    review = state.store.read_json("review.json") or {}
    review[flag_id] = {"decision": decision, "reviewer": reviewer, "note": note,
                       "date": time.strftime("%Y-%m-%d")}
    state.store.write_json("review.json", review)
    return review[flag_id]


def write_report(state, path: str | None = None):
    """Writes the run's report: HTML, Markdown and JSON.

    Backs :meth:`~pyhealth.autoimprove.AutoImprover.report`; see there.
    ``state`` is the run's :class:`RunState`.

    Examples:
        >>> write_report(improver.state, "runs/mortality/report.html")  # doctest: +SKIP
    """
    report = build_report(
        state.trials, metric=state.metric, maximize=state.maximize,
        promote_se=state.promote_se, one_se=state.one_se, space=state.space,
        task=state._task, lessons=state.lessons,
        test=state.store.read_json("test.json"),
        attribution=state.store.read_json("attribution.json"),
        dropped_models=state.dropped_models, rule=state.selection_rule(),
        card=state.task_card, explanation=state.store.read_json("explain.json"),
        review=state.store.read_json("review.json") or {},
        confirmed=state.confirmed, pruning=state.store.read_json("prune.json"),
        confirm_se=state.confirm_se, fold_events=state._fold_events(),
        min_events=state.min_events_per_fold, signal=state.store.read_json("signal.json"),
        guardrails=guardrails.guardrail_summary(state), findings=state.findings,
    )
    if path is None:
        path = state.store.path("report.html")
    if path is not None:
        report.save(path)
    return report
