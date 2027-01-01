"""Preserve disclosures and identify the fitted run behind each evaluation."""

import hashlib
import json
import warnings
from collections.abc import Mapping
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from pydantic import TypeAdapter

from .config import Documentation, ExperimentId, Paper


def experiment_key(paper: dict, model: str) -> str:
    """Group fits of one cited outcome and port across training recipes.

    Examples:
        >>> paper = {"citation": "Example, 2025", "dataset": "ICU", "task": "Mortality"}
        >>> key = experiment_key(paper, "pyhealth.models.RNN")
        >>> key == experiment_key(dict(paper, metrics=[]), "pyhealth.models.RNN")
        True
    """
    identity = [paper.get(k) for k in ("citation", "locator", "dataset", "task")]
    name = json.dumps(["pyhealth.reproductions", *identity, model])
    return str(uuid5(NAMESPACE_URL, name))


def new_run_id() -> str:
    """Generate an identity independent of paths, seeds and scores.

    Examples:
        >>> UUID(new_run_id()).version
        4
    """
    return str(uuid4())


def _report_digest(report: dict) -> str:
    return hashlib.sha256(
        json.dumps(
            report, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


class TrainingProvenance:
    """Read only the aggregate provenance of a completed training report.

    Examples:
        >>> saved = TrainingProvenance({"deviations": ["Other cohort"]}, ["roc_auc"])
        >>> saved.snapshot()["deviations"]
        ['Other cohort']
    """

    def __init__(self, report: dict, metrics: list[str]):
        self.metrics = set(metrics)
        self.digest = _report_digest(report)
        run_id = report.get("run_id")
        if "run_id" not in report and "training_run_id" not in report:
            # Legacy reports have no generated identity. Identical legacy
            # reports cannot be distinguished; do not invent an independent run.
            self.run_id = f"legacy-sha256:{self.digest}"
        else:
            try:
                if (
                    str(UUID(run_id)) != run_id
                    or report.get("training_run_id") != run_id
                ):
                    raise ValueError
            except (ValueError, TypeError, AttributeError) as exc:
                raise ValueError("Invalid saved training run identity") from exc
            self.run_id = run_id

        paper = report.get("paper")
        self.paper = (
            Paper.model_validate(paper).model_dump() if paper is not None else None
        )
        if (
            self.paper is not None
            and [m["name"] for m in self.paper["metrics"]] != metrics
        ):
            raise ValueError("Saved paper metrics differ from training metrics")

        deviations = report.get("deviations")
        if deviations is not None and (
            not isinstance(deviations, list)
            or any(not isinstance(d, str) or not d.strip() for d in deviations)
        ):
            raise ValueError("Invalid saved training deviations")
        self.deviations = deviations
        # Older reports only stored summaries. Never reconstruct missing notes
        # from the evaluation YAML or validate historical paths against it.
        self.documentation = None
        if "documentation" in report:
            notes = Documentation.model_validate(report["documentation"])
            if notes.deviation_summaries != deviations:
                raise ValueError(
                    "Saved documentation disagrees with training deviations"
                )
            self.documentation = notes.model_dump(exclude_none=True)

        summary = report.get("summary")
        inferred = None
        if summary is not None:
            if (
                not isinstance(summary, dict)
                or set(summary) != set(metrics)
                or any(
                    not isinstance(row, dict) or "port_minus_paper" not in row
                    for row in summary.values()
                )
            ):
                raise ValueError("Invalid saved training comparison summary")
            inferred = {
                key for key, row in summary.items() if row["port_minus_paper"] is None
            }
        excluded = report.get("excluded_paper_gaps")
        if excluded is not None:
            if (
                not isinstance(excluded, list)
                or any(not isinstance(key, str) for key in excluded)
                or not set(excluded).issubset(metrics)
                or len(set(excluded)) != len(excluded)
                or (inferred is not None and set(excluded) != inferred)
            ):
                raise ValueError("Invalid saved withheld paper gaps")
            inferred = set(excluded)
        self.excluded = inferred

    def experiment_id(self, report: dict, model: str) -> str:
        """Use the original identity even when a later citation is corrected."""
        if "experiment_id" in report:
            return TypeAdapter(ExperimentId).validate_python(report["experiment_id"])
        if self.paper is not None:
            return experiment_key(self.paper, model)
        # No source information to support grouping unrelated legacy fits.
        return str(uuid5(NAMESPACE_URL, self.run_id))

    def snapshot(self) -> dict:
        """Retain original disclosures; null means unavailable, not none."""
        return {
            "paper": self.paper,
            "documentation": self.documentation,
            "deviations": self.deviations,
            "excluded_paper_gaps": sorted(self.excluded)
            if self.excluded is not None
            else None,
        }

    def _deviation_changes(
        self, notes: Documentation, corrections: Mapping[int, int | None]
    ) -> tuple[list[str], dict]:
        """Match full notes across reordered lists and preserve unmatched training facts."""
        original = self.deviations or []
        current = notes.deviation_summaries
        # Match each note once. Legacy reports only have text, so accept
        # an unchanged reason when the YAML adds a scope to a legacy note.
        saved = (
            self.documentation["deviations"]
            if self.documentation is not None
            else original
        )
        retained = set()
        repeated = set()
        for j, note in enumerate(notes.deviations, 1):
            candidates = (
                (note.model_dump(exclude_none=True),)
                if self.documentation is not None
                else (current[j - 1], note.reason)
            )
            for i, entry in enumerate(saved, 1):
                if i not in retained and entry in candidates:
                    retained.add(i)
                    repeated.add(j)
                    break
        replacements = set()
        corrected = []
        for source, target in corrections.items():
            if (
                type(source) is not int
                or not 1 <= source <= len(original)
                or source in retained
            ):
                raise ValueError(
                    "Correct only a training deviation omitted from the evaluation"
                )
            if target is not None:
                if (
                    type(target) is not int
                    or not 1 <= target <= len(current)
                    or target in repeated
                    or target in replacements
                ):
                    raise ValueError(
                        "Each replacement must name a distinct new evaluation deviation"
                    )
                replacements.add(target)
            corrected.append({"training_index": source, "evaluation_index": target})

        inherited = [text for i, text in enumerate(original, 1) if i not in corrections]
        omitted = [
            text
            for i, text in enumerate(original, 1)
            if i not in corrections and i not in retained
        ]
        added = [
            text
            for j, text in enumerate(current, 1)
            if j not in repeated and j not in replacements
        ]
        effective = inherited + [
            text for j, text in enumerate(current, 1) if j not in repeated
        ]
        return list(dict.fromkeys(effective)), {
            "inherited": inherited,
            "omitted": omitted,
            "added": added,
            "corrected": corrected,
        }

    def evaluation_disclosures(
        self,
        paper: dict,
        notes: Documentation,
        excluded: set[str],
        reinstated: set[str],
        reason: str | None,
        correct_deviations: Mapping[int, int | None] | None = None,
    ) -> tuple[list[str], set[str], dict | None, dict]:
        """Resolve effective disclosures and record changes separately from the fit."""
        deviations, changes = self._deviation_changes(notes, correct_deviations or {})
        # Missing legacy evidence withholds original metrics by default. An
        # explicit empty exclusion list instead confirms every gap was eligible.
        inherited = self.metrics if self.excluded is None else self.excluded
        metrics = {m["name"]: m["reported_value"] for m in paper["metrics"]}
        if not reinstated.issubset(inherited.intersection(metrics)):
            raise ValueError(
                "Only withheld original metrics requested for replay can be reinstated"
            )
        if reinstated.intersection(excluded):
            raise ValueError("Cannot withhold and reinstate the same paper gap")

        changed = []
        if self.paper is not None:
            for key in ("title", "citation", "locator", "dataset", "task", "training"):
                if self.paper.get(key) != paper.get(key):
                    changed.append(key)
            original = {m["name"]: m["reported_value"] for m in self.paper["metrics"]}
            changed.extend(
                f"metrics.{key}.reported_value"
                for key in metrics.keys() & original.keys()
                if metrics[key] != original[key]
            )
        correcting = bool(changed or reinstated or changes["corrected"])
        if correcting and (not reason or not reason.strip()):
            raise ValueError(
                "Paper changes, deviation corrections and reinstated gaps require a correction reason"
            )
        if reason and not correcting:
            raise ValueError(
                "A correction reason requires a paper change, deviation correction or explicit "
                "reinstatement (--reinstate-paper-gap)"
            )
        correction = (
            {
                "reason": reason,
                "paper_fields": sorted(changed),
                "reinstated_paper_gaps": sorted(reinstated),
            }
            if reason
            else None
        )
        effective = {
            key
            for key in metrics
            if key in excluded or (key in inherited and key not in reinstated)
        }
        if changes["omitted"]:
            count = len(changes["omitted"])
            warnings.warn(
                f"Evaluation omitted {count} training deviation{'s' if count != 1 else ''}. "
                "See deviation_changes.omitted for the retained entries.",
                stacklevel=3,
            )
        if reinstated:
            warnings.warn(
                "Reinstated paper comparisons for this evaluation: "
                + ", ".join(sorted(reinstated)),
                stacklevel=3,
            )
        return deviations, effective, correction, changes
