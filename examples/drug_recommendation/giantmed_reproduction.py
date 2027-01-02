"""Run a paired GiantMed reproduction or a labelled MIMIC-III demo smoke test.

Run from a PyHealth source checkout. The full mode requires a local model and
MEDI/mapping resources; no remote LLM service is supported. See
``docs/api/medication_reproduction.rst`` for the protocol and limitations.
"""

import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import subprocess
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from examples.drug_recommendation.giantmed_mimic3 import (
    count_chat_tokens,
    load_reference_ndc_atc3,
    ndc_coverage,
)
from pyhealth.datasets import MIMIC3Dataset, PatientSplit
from pyhealth.medcode import ATC, ICD9CM, ICD9PROC, CrossMap
from pyhealth.models import HuggingFaceGiantMedGenerator, MediEvidenceFilter, SafeDrug
from pyhealth.processors import MultiLabelProcessor
from pyhealth.reproductions.giantmed import _train_model, run_giantmed_split
from pyhealth.reproductions.medication_metrics import (
    paired_patient_bootstrap,
    score_medication_predictions,
)
from pyhealth.reproductions.predictions import (
    _private_path,
    load_prediction_cache,
    save_prediction_cache,
)
from pyhealth.tasks import DrugRecommendationMIMIC3

PAPER = {
    "citation": "https://doi.org/10.1145/3770854.3780297",
    "table": "Table 2, MIMIC-III, GiantMed_SD and SafeDrug",
    "giantmed": {
        "jaccard": 0.5326,
        "f1": 0.6871,
        "pr_auc": 0.7550,
        "ddi_rate": 0.0652,
        "mean_medications": 18.09,
    },
    "safedrug": {
        "jaccard": 0.5062,
        "f1": 0.6671,
        "pr_auc": 0.7496,
        "ddi_rate": 0.0675,
        "mean_medications": 19.23,
    },
}


def _demo_mapping(prescriptions):
    """Use only unambiguous PyHealth mappings for a non-paper demo."""
    mapper = CrossMap.load("NDC", "ATC")
    opener = gzip.open if prescriptions.suffix == ".gz" else open
    with opener(prescriptions, "rt", encoding="utf-8-sig", newline="") as stream:
        codes = {
            str(row.get("ndc", row.get("NDC", ""))).strip()
            for row in csv.DictReader(stream)
        }
    mapping = {}
    for code in sorted(codes - {"", "0"}):
        targets = {
            str(target)
            for target in mapper.map(code, target_kwargs={"level": 3})
            if target
        }
        if len(targets) == 1:
            mapping[code] = next(iter(targets))
    return mapping


def _raw_part(dataset, task, part):
    wanted = {
        (str(part[i]["patient_id"]), str(part[i]["visit_id"])) for i in range(len(part))
    }
    raw = []
    for patient in part.patient_to_index:
        for sample in task(dataset.get_patient(patient)):
            if (str(sample["patient_id"]), str(sample["visit_id"])) in wanted:
                raw.append(sample)
    return raw


def _names(raw_samples, codes):
    result = {}
    for field, terminology in (
        ("conditions", ICD9CM()),
        ("procedures", ICD9PROC()),
        ("drugs", ATC()),
    ):
        values = (
            set(codes)
            if field == "drugs"
            else {
                code
                for sample in raw_samples
                for visit in sample[field]
                for code in visit
            }
        )
        result[field] = {
            code: terminology.lookup(code) for code in values if code in terminology
        }
    return result


def _fake_generator(prompt):
    line = next(line for line in prompt.splitlines() if line.startswith("Candidates: "))
    candidates = json.loads(line.removeprefix("Candidates: "))
    if isinstance(candidates, list):
        candidates = [row[0] for row in candidates]
    return json.dumps({code: 0.8 for code in candidates})


def _local_model(path, max_new_tokens):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, torch_dtype="auto", device_map="auto"
    )
    generator = HuggingFaceGiantMedGenerator(
        model,
        tokenizer,
        max_new_tokens=max_new_tokens,
        temperature=0.7,
        top_p=0.95,
        top_k=20,
    )
    return generator, lambda prompt: count_chat_tokens(tokenizer, prompt)


def _write_result(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Never replace an earlier aggregate; each experiment gets its own output.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False, sort_keys=True)
        stream.write("\n")


def _file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _code_revision():
    try:
        root = Path(__file__).resolve().parents[2]
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True, cwd=root
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
            cwd=root,
        )
        return {"commit": revision, "dirty": bool(status.strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def _save_model(path, model):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "wb") as stream:
        torch.save(model.state_dict(), stream)


def _summarize(reports):
    """Summarize distinct, compatible seeds without pooling their intervals."""
    if not reports:
        raise ValueError("at least one seed report is required")
    reference = reports[0]
    identity = (
        "run_kind",
        "training",
        "configuration",
        "mapping",
        "generation",
        "resources",
        "code",
        "prompt",
        "software",
    )
    if reference.get("run_kind") not in ("demo", "full"):
        raise ValueError("only original demo or full reports can be summarized")
    code = reference.get("code") or {}
    if reference["run_kind"] == "full" and (
        code.get("dirty") is not False or not code.get("commit")
    ):
        raise ValueError("full seed summaries require a known, clean code revision")
    for report in reports[1:]:
        if any(report.get(key) != reference.get(key) for key in identity):
            raise ValueError("seed reports have different configurations or provenance")
    seeds = [report["seed"] for report in reports]
    if len(set(seeds)) != len(seeds):
        raise ValueError("seed reports must have distinct seeds")
    metric_names = ("jaccard", "f1", "pr_auc", "ddi_rate", "mean_medications")
    result = {}
    for arm in ("giantmed", "safedrug", "gru"):
        result[arm] = {}
        for metric in metric_names:
            values = np.asarray(
                [report["scores"][arm][metric] for report in reports], dtype=float
            )
            if not np.isfinite(values).all():
                raise ValueError("seed metrics must be finite")
            result[arm][metric] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else None,
            }
    gaps = {}
    for metric in metric_names:
        values = np.asarray(
            [
                report["scores"]["giantmed"][metric] - report["scores"]["gru"][metric]
                for report in reports
            ],
            dtype=float,
        )
        if not np.isfinite(values).all():
            raise ValueError("seed differences must be finite")
        gaps[metric] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else None,
        }
    return {
        "kind": "seed_summary",
        "source_run_kind": reference["run_kind"],
        "seeds": sorted(seeds),
        "scores": result,
        "giantmed_minus_gru": gaps,
        "paper_comparable": False,
        "paper_reference": PAPER,
        "limitations": [
            "seeds are not the paper's five folds",
            "between-seed standard deviations do not replace paired patient bootstrap intervals",
            "paper comparability has not been established",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--demo",
        action="store_true",
        help="MIMIC-III demo, unambiguous PyHealth mappings and a fake LLM",
    )
    parser.add_argument(
        "--root", help="MIMIC-III data directory; required in full mode"
    )
    parser.add_argument("--ndc-rxcui", help="reference NDC-to-RxCUI mapping file")
    parser.add_argument("--ndc-atc", help="reference RxCUI-to-ATC mapping file")
    parser.add_argument("--medi", help="MEDI indications CSV")
    parser.add_argument("--ingredient-cache", help="RxCUI ingredient mapping JSON")
    parser.add_argument(
        "--model-path", help="local model directory, required in full mode"
    )
    parser.add_argument(
        "--model-revision", help="public model identifier and revision for provenance"
    )
    parser.add_argument(
        "--private-dir",
        help="owner-only data/prediction cache directory outside a Git checkout",
    )
    parser.add_argument(
        "--output", required=True, help="new aggregate-only result.json path"
    )
    parser.add_argument(
        "--replay",
        help="private predictions.npz to rescore without training or LLM calls",
    )
    parser.add_argument(
        "--summarize",
        nargs="+",
        help="aggregate distinct compatible seed result.json files",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--device", default="cpu", help="training device, e.g. cpu or cuda"
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--max-prompt-tokens", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--candidate-batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.replay and args.summarize:
        parser.error("choose --replay or --summarize")
    if args.bootstrap_replicates < 2:
        parser.error("--bootstrap-replicates must be at least two")
    if args.summarize:
        reports = [
            json.loads(Path(path).read_text(encoding="utf-8"))
            for path in args.summarize
        ]
        _write_result(args.output, _summarize(reports))
        return
    if args.replay:
        predictions = load_prediction_cache(args.replay)
        scores = score_medication_predictions(predictions)
        source_kind = predictions.provenance.get("run_kind")
        if source_kind not in ("demo", "full", "synthetic"):
            source_kind = "unknown"
        intervals = paired_patient_bootstrap(
            predictions,
            replicates=args.bootstrap_replicates,
            seed=predictions.seed,
            include_arms=True,
        )
        safe_intervals = paired_patient_bootstrap(
            predictions,
            arm="safedrug",
            baseline="gru",
            replicates=args.bootstrap_replicates,
            seed=predictions.seed,
            include_arms=True,
        )
        refine_intervals = paired_patient_bootstrap(
            predictions,
            arm="giantmed",
            baseline="safedrug",
            replicates=args.bootstrap_replicates,
            seed=predictions.seed,
        )
        report = {
            "kind": "private_prediction_replay",
            "source_run_kind": source_kind,
            "seed": predictions.seed,
            "scores": scores,
            "giantmed_minus_gru": {
                k: scores["giantmed"][k] - scores["gru"][k] for k in scores["gru"]
            },
            "paired_patient_bootstrap_95pct": intervals["gap"],
            "arm_patient_bootstrap_95pct": {
                **intervals["arms"],
                "safedrug": safe_intervals["arms"]["safedrug"],
            },
            "safedrug_minus_gru": {
                k: scores["safedrug"][k] - scores["gru"][k] for k in scores["gru"]
            },
            "safedrug_minus_gru_bootstrap_95pct": safe_intervals["gap"],
            "giantmed_minus_safedrug": {
                k: scores["giantmed"][k] - scores["safedrug"][k] for k in scores["gru"]
            },
            "giantmed_minus_safedrug_bootstrap_95pct": refine_intervals,
            "paper_comparable": False,
            "paper_reference": PAPER,
            "limitations": [
                "rescored cached predictions; no model or LLM was run",
                "comparability to the paper has not been established",
            ],
        }
        _write_result(args.output, report)
        return
    if args.workers < 1:
        parser.error("--workers must be positive")
    if (
        min(
            args.epochs,
            args.batch_size,
            args.max_prompt_tokens,
            args.max_new_tokens,
            args.candidate_batch_size,
        )
        < 1
    ):
        parser.error(
            "epochs, batch size, token limits and candidate batch size must be positive"
        )
    if (
        not np.isfinite(args.learning_rate)
        or args.learning_rate <= 0
        or not 0 <= args.seed < 2**32
    ):
        parser.error("learning rate must be positive and seed must be in [0, 2**32)")
    if not args.private_dir:
        parser.error("--private-dir is required unless --replay is used")
    reference_args = (args.ndc_rxcui, args.ndc_atc)
    if bool(reference_args[0]) != bool(reference_args[1]):
        parser.error("supply both --ndc-rxcui and --ndc-atc")
    if not args.demo and not all(
        (
            args.root,
            *reference_args,
            args.medi,
            args.ingredient_cache,
            args.model_path,
            args.model_revision,
        )
    ):
        parser.error(
            "full mode requires --root, both NDC maps, --medi, --ingredient-cache, --model-path and --model-revision"
        )
    if not args.demo and not Path(args.model_path).is_dir():
        parser.error("--model-path must be a local directory")
    if not args.demo and any(
        not Path(path).is_file()
        for path in (*reference_args, args.medi, args.ingredient_cache)
    ):
        parser.error("full-mode mapping, MEDI and ingredient files must exist locally")
    if not args.demo and (
        args.model_revision.startswith(("/", ".", "~"))
        or any(ch.isspace() for ch in args.model_revision)
    ):
        parser.error(
            "--model-revision must be a public model identifier, not a local path"
        )
    if args.demo and any((args.model_path, args.medi, args.ingredient_cache)):
        parser.error("demo mode uses an offline fake LLM and disables MEDI")
    # Validate outside-Git and owner-only before loading any dataset.
    private_file = _private_path(
        Path(args.private_dir) / "predictions.npz", create=True
    )
    if private_file.exists():
        raise FileExistsError("private prediction cache already exists")
    if any(
        (private_file.parent / name).exists() for name in ("safedrug.ckpt", "gru.ckpt")
    ):
        raise FileExistsError(
            "private checkpoint already exists; choose a fresh private directory"
        )
    if Path(args.output).exists():
        raise FileExistsError("aggregate result already exists")
    root = (
        Path(args.root)
        if args.root
        else Path(__file__).resolve().parents[2] / "test-resources/core/mimic3demo"
    )
    prescriptions = root / "PRESCRIPTIONS.csv.gz"
    if not prescriptions.exists():
        prescriptions = prescriptions.with_suffix("")
    ndc_map = (
        load_reference_ndc_atc3(*reference_args)
        if all(reference_args)
        else _demo_mapping(prescriptions)
    )
    if args.demo:
        # Fix the label universe from the public ATC ontology, not from demo
        # patients, before fitting or inspecting train/validation/test labels.
        label_codes = sorted(
            str(code) for code in ATC().graph.nodes if len(str(code)) == 4
        )
        allowed = set(label_codes)
        ndc_map = {ndc: atc for ndc, atc in ndc_map.items() if atc in allowed}
    else:
        label_codes = sorted(set(ndc_map.values()))
    if not ndc_map:
        raise ValueError("selected mapping contains no NDC-to-ATC3 labels")
    mapped, total = ndc_coverage(prescriptions, ndc_map)
    task = DrugRecommendationMIMIC3(ndc_to_atc3=ndc_map)
    dataset = MIMIC3Dataset(
        root=str(root),
        tables=["diagnoses_icd", "procedures_icd", "prescriptions"],
        cache_dir=str(private_file.parent / "dataset-cache"),
        num_workers=args.workers,
    )
    fixed_labels = MultiLabelProcessor(labels=label_codes)
    train, validation, test = dataset.set_task(
        task,
        split=PatientSplit((2 / 3, 1 / 6, 1 / 6), seed=args.seed),
        output_processors={"drugs": fixed_labels},
        num_workers=args.workers,
    )
    raw_train = _raw_part(dataset, task, train)
    raw_test = _raw_part(dataset, task, test)
    vocabulary = [
        code
        for code, _ in sorted(
            train.output_processors["drugs"].label_vocab.items(),
            key=lambda item: item[1],
        )
    ]
    names = _names(raw_train + raw_test, vocabulary)
    evidence = None
    medi_outcomes = Counter()
    medi_metadata = None
    if not args.demo:
        medi_filter = MediEvidenceFilter.from_reference_files(
            raw_train,
            prescriptions,
            args.medi,
            args.ndc_rxcui,
            args.ndc_atc,
            args.ingredient_cache,
            ndc_to_atc3=lambda ndc: task.map_drugs([ndc]),
        )
        medi_metadata = {
            "profile": "all_medi",
            "history_rescue": True,
            "ancestor_match": False,
            "training_visit_drug_entries": len(medi_filter.visit_drug_ingredients),
            "entries_with_ingredients": sum(
                bool(v) for v in medi_filter.visit_drug_ingredients.values()
            ),
        }

        def evidence(query, neighbour, drug):
            status = medi_filter.evidence_status(query, neighbour, drug)
            medi_outcomes[status] += 1
            return status in {"history_rescue", "indication_match"}

        generator, counter = _local_model(args.model_path, args.max_new_tokens)
    else:
        generator, counter = _fake_generator, None

    def train_and_save(model, train_part, val_part, **kwargs):
        selected = _train_model(model, train_part, val_part, **kwargs)
        name = "safedrug.ckpt" if isinstance(selected, SafeDrug) else "gru.ckpt"
        _save_model(private_file.parent / name, selected)
        return selected

    predictions, report = run_giantmed_split(
        train,
        validation,
        test,
        raw_train=raw_train,
        raw_test=raw_test,
        generate=generator,
        run_kind="demo" if args.demo else "full",
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        device=args.device,
        code_names=names,
        evidence_filter=evidence,
        token_counter=counter,
        max_prompt_tokens=args.max_prompt_tokens if counter else None,
        candidate_batch_size=args.candidate_batch_size if counter else None,
        bootstrap_replicates=args.bootstrap_replicates,
        train_fn=train_and_save,
    )
    report["paper_reference"] = PAPER
    report["medi"] = (
        None
        if medi_metadata is None
        else {**medi_metadata, "filter_invocations": dict(medi_outcomes)}
    )
    report["mapping"] = {
        "source": "reference_files"
        if all(reference_args)
        else "demo_unambiguous_pyhealth_crossmap",
        "mapped_rows": mapped,
        "usable_rows": total,
        "fixed_label_count": len(vocabulary),
    }
    report["generation"] = {
        "kind": "fake" if args.demo else "local_transformers",
        "model_revision": args.model_revision,
        "temperature": 0.7 if not args.demo else None,
        "max_new_tokens": args.max_new_tokens if not args.demo else None,
    }
    import polars

    report["software"] = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
        "polars": str(polars.__version__),
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
    }
    if not args.demo:
        import transformers

        report["software"]["transformers"] = str(transformers.__version__)
    report["code"] = _code_revision()
    report["resources"] = {
        name: _file_digest(path)
        for name, path in {
            "ndc_rxcui_sha256": args.ndc_rxcui,
            "ndc_atc_sha256": args.ndc_atc,
            "medi_sha256": args.medi,
            "ingredients_sha256": args.ingredient_cache,
        }.items()
        if path
    }
    report["resources"]["medication_vocabulary_sha256"] = hashlib.sha256(
        json.dumps(vocabulary, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    report["resources"]["ddi_matrix_sha256"] = hashlib.sha256(
        np.asarray(predictions.ddi_adj, dtype=np.uint8).tobytes()
    ).hexdigest()
    report["checkpoints"] = "selected validation-loss model states saved privately"
    report["limitations"].extend(
        ["demo mode uses a fake LLM and is not paper evidence"]
        if args.demo
        else [
            "the clinical dataset and local LLM must be assessed under the data-use agreement"
        ]
    )
    predictions = replace(
        predictions,
        provenance={
            "run_kind": report["run_kind"],
            "code": report["code"],
            "resources": report["resources"],
            "generation": report["generation"],
            "software": report["software"],
            "training": report["training"],
            "prompt": report["prompt"],
            "checkpoint_sha256": {
                "safedrug": _file_digest(private_file.parent / "safedrug.ckpt"),
                "gru": _file_digest(private_file.parent / "gru.ckpt"),
            },
        },
    )
    save_prediction_cache(private_file, predictions)
    _write_result(args.output, report)
    print(
        json.dumps(
            {
                "run_kind": report["run_kind"],
                "paper_comparable": report["paper_comparable"],
                "visits": report["split_visit_counts"],
                "refinement": report["refinement"],
            }
        )
    )


if __name__ == "__main__":
    main()
