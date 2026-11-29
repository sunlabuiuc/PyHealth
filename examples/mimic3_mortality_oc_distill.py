"""OC-Distill on MIMIC-III: full pipeline and ablation study.

Reproduces the pipeline of *OC-Distill: Ontology-aware Contrastive Learning
with Cross-Modal Distillation for ICU Risk Prediction* (Liang et al., MLHC
2026, https://arxiv.org/abs/2604.16878) with PyHealth:

1. Task: :class:`~pyhealth.tasks.OCDistillMortalityMIMIC3` (or the
   length-of-stay task) turns MIMIC-III into ICU stays with hourly vitals,
   notes and ICD-9 codes.
2. Stage 1: :meth:`~pyhealth.models.OCDistill.pretrain` pretrains the vitals
   encoder with the ontology-weighted contrastive loss.
3. Stage 2: an :class:`~pyhealth.models.OCDistillTeacher` (vitals + notes) is
   trained and distilled into the vitals-only student.

Ablations (each repeated over ``--seeds`` patient splits; test AUROC/AUPRC):

* Model, pretraining (the paper's Table 3, plus its Table 4 "Unimodal
  Transformer" baseline): no pretraining, SimCLR, flat-diagnosis,
  ontology-aware.
* Model, distillation: ontology pretraining without distillation vs. with
  distillation at ``lambda`` in {0.5, 2 (paper), 5}.
* Model, ontology weighting: ``gamma`` in {1, 5 (paper), 10}.
* Task configuration: the full method on the default cohort (48 h window,
  single-ICU-stay admissions), on a 72 h window, and on the cohort without
  the single-stay rule.

Usage (reduced-scale MIMIC-III data, downloaded automatically)::

    python examples/mimic3_mortality_oc_distill.py --download
    # quick CPU smoke test with a tiny text encoder:
    python examples/mimic3_mortality_oc_distill.py --download --quick
    # length of stay instead of mortality:
    python examples/mimic3_mortality_oc_distill.py --task los

The same command runs on full MIMIC-III with ``--root`` pointing at it (use
``--note-source notes`` to keep only stays with notes, as the paper).

Experimental setup and deviations from the paper:

* Data: with limited resources, the tasks run on reduced-scale MIMIC-III
  data instead of the full database. With the default cohort this is 58 ICU
  stays (17 deaths), about 0.3% of the paper's 48 h cohort, so every
  metric has a wide confidence interval; results show that the pipeline
  and its variants work, not the paper's numbers.
  Signal check: on this data (72 stays without the single-stay rule) no
  single 48 h vital aggregate (mean, min or max of each of the 12 vitals)
  reaches an in-sample mortality AUROC outside 0.40-0.60, and the labels
  match ``ADMISSIONS.csv``. Near-chance test AUROCs, even below 0.5 (a known
  effect of held-out evaluation on tiny samples without signal), are
  therefore expected for every vitals-only model here.
* Notes: the reduced-scale data has no note text, so the teacher reads structured
  pseudo-notes (age, sex, admission type and source, admission diagnosis,
  care unit, drugs started and abnormal labs in the window) instead of
  clinical notes. No discharge diagnosis or outcome enters them.
* Scale: contrastive pretraining uses the whole training split as one batch
  (the paper: 4096) and fewer epochs; model selection uses the validation
  loss (the paper: validation AUROC, unstable on a dozen stays).
* GPT-4o note summaries (``p_summary``) are not used.

Results (reduced-scale MIMIC-III, Colab L4 GPU, default settings; test AUROC, mean ±
std over patient splits; 48 h window, single-stay cohort of 58 stays):

=============================================  ==============  =============
Configuration                                  Mortality (5)   LOS (3 seeds)
=============================================  ==============  =============
Teacher (vitals + pseudo-notes)                0.389 ± 0.255   0.570 ± 0.076
No pretraining (unimodal transformer)          0.307 ± 0.156   0.560 ± 0.043
SimCLR pretraining                             0.374 ± 0.118   0.553 ± 0.046
Flat-diagnosis pretraining                     0.393 ± 0.102   0.601 ± 0.056
Ontology pretraining                           0.490 ± 0.128   0.538 ± 0.057
OC-Distill (ontology + lambda=2, paper)        0.345 ± 0.122   0.565 ± 0.052
OC-Distill, lambda=0.5                         0.439 ± 0.100   0.530 ± 0.048
OC-Distill, lambda=5                           0.410 ± 0.065   0.576 ± 0.043
OC-Distill, gamma=1                            0.435 ± 0.162   --
OC-Distill, gamma=10                           0.265 ± 0.104   --
=============================================  ==============  =============

Task configurations, mortality, OC-Distill vs. no pretraining: 72 h window
(35 stays) 0.320 ± 0.221 vs. 0.387 ± 0.226; all admissions (72 stays)
0.392 ± 0.222 vs. 0.269 ± 0.137.

Findings:

* As expected from the signal check above, every vitals-only mortality
  model is at or below chance and AUPRC stays near the ~0.29 prevalence;
  with test sets of 10-17 stays, the standard deviations (0.1-0.25) exceed
  most differences. No configuration is reliably better in absolute terms.
* Pretraining shows the paper's ordering on mortality: on the same splits,
  ontology-aware pretraining beats no pretraining in 5/5 seeds (mean paired
  AUROC gain +0.18), ahead of flat-diagnosis (+0.09) and SimCLR (+0.07).
  ontology > flat > SimCLR is the order of the paper's Table 3, and all
  three beat no pretraining (the paper's Table 4 Transformer / Table 5
  scratch setting). At this scale it is suggestive only (one-sided sign
  test p = 0.03).
* Distillation did not help here: the teacher itself is near chance, since
  pseudo-notes carry much less than real clinical notes, so there is little
  to transfer. lambda = 0.5 hurt the pretrained student least.
* gamma = 10 (very weak negatives for similar patients) was the only
  setting worse than no pretraining; gamma in {1, 5} behaved similarly.
* Length of stay is slightly above chance (macro AUROC 0.53-0.60) with no
  consistent differences between configurations.
* Reproducing the paper's effect sizes (mortality AUROC 0.793) needs the
  full-scale MIMIC-III database and its clinical notes; the code runs on it
  unchanged (``--root``).

Contributor: Jinyang Jin (NetID: jj39)
"""

import argparse
import copy
import json
import os
import random
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import label_binarize

from pyhealth.datasets import MIMIC3Dataset, get_dataloader, split_by_patient
from pyhealth.models import OCDistill, OCDistillTeacher
from pyhealth.models.oc_distill import code_similarity_matrix, icd9_code_paths
from pyhealth.tasks import OCDistillLengthOfStayMIMIC3, OCDistillMortalityMIMIC3
from pyhealth.trainer import Trainer

DATA_URL = (
    "https://physionet.org/static/published-projects/mimiciii-demo/"
    "mimic-iii-clinical-database-demo-1.4.zip"
)
TABLES = ["chartevents", "labevents", "diagnoses_icd", "noteevents", "prescriptions"]


# ---------------------------------------------------------------------- #
# Data
# ---------------------------------------------------------------------- #
def _find_root(directory: Path) -> Path | None:
    """Returns the extracted MIMIC-III folder under ``directory``, if any."""
    found = sorted(directory.glob("*/ADMISSIONS.csv*"))
    return found[0].parent if found else None


def download_data(directory: Path) -> Path:
    """Downloads and extracts the reduced-scale MIMIC-III data; returns its root."""
    root = _find_root(directory)
    if root is not None:
        return root
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / "mimic3_data.zip"
    print(f"Downloading the reduced-scale MIMIC-III data to {archive} ...")
    urllib.request.urlretrieve(DATA_URL, archive)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(directory)
    return _find_root(directory)


def make_task(task: str, hours: int, note_source: str, single_stay_only: bool):
    cls = (
        OCDistillMortalityMIMIC3 if task == "mortality" else OCDistillLengthOfStayMIMIC3
    )
    return cls(
        observation_hours=hours,
        note_source=note_source,
        single_stay_only=single_stay_only,
    )


def label_of(sample, key):
    return int(torch.as_tensor(sample[key]).reshape(-1)[0].item())


def split(samples, key, seed, binary):
    """Patient split 60/20/20; for binary labels, both classes in val/test."""
    for attempt in range(100):
        parts = split_by_patient(samples, [0.6, 0.2, 0.2], seed=seed + 1000 * attempt)
        if not binary or all(
            len({label_of(s, key) for s in part}) == 2 for part in parts[1:]
        ):
            return parts
    raise RuntimeError("could not find a split with both classes in val and test")


# ---------------------------------------------------------------------- #
# Evaluation
# ---------------------------------------------------------------------- #
def scores(trainer, loader, binary):
    """Test AUROC and AUPRC (macro one-vs-rest for multiclass, as the paper)."""
    y_true, y_prob, _ = trainer.inference(loader)
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    if binary:
        y_true, y_prob = y_true.reshape(-1), y_prob.reshape(-1)
        return {
            "auroc": float(roc_auc_score(y_true, y_prob)),
            "auprc": float(average_precision_score(y_true, y_prob)),
        }
    y_true = y_true.reshape(-1).astype(int)
    present = np.unique(y_true)
    onehot = label_binarize(y_true, classes=np.arange(y_prob.shape[1]))[:, present]
    probs = y_prob[:, present]
    keep = (onehot.sum(0) > 0) & (onehot.sum(0) < len(y_true))  # both outcomes
    return {
        "auroc": float(roc_auc_score(onehot[:, keep], probs[:, keep], average="macro")),
        "auprc": float(
            average_precision_score(onehot[:, keep], probs[:, keep], average="macro")
        ),
    }


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------- #
# One cohort, one seed
# ---------------------------------------------------------------------- #
def run_cohort(
    samples, args, seed, experiments, report_teacher, label_key, device, code_paths
):
    """Runs the requested experiments on one patient split.

    ``experiments`` maps a name to ``(similarity, gamma, lambda)``, with
    similarity None for no pretraining and lambda 0 for no distillation.
    With ``report_teacher`` the teacher's own test scores are added as
    ``"teacher (vitals + notes)"``. Returns
    ``{name: {"auroc": ..., "auprc": ...}}``.
    """
    binary = args.task == "mortality"
    train, val, test = split(samples, label_key, seed, binary)
    set_seed(seed)
    loaders = {
        "train": get_dataloader(train, args.batch_size, shuffle=True, seed=seed),
        "val": get_dataloader(val, args.batch_size),
        "test": get_dataloader(test, args.batch_size),
        "pretrain": get_dataloader(
            train, args.pretrain_batch_size, shuffle=True, seed=seed
        ),
    }
    pos_weight = None
    if binary:
        labels = np.array([label_of(s, label_key) for s in train])
        pos_weight = float((labels == 0).sum() / max((labels == 1).sum(), 1))

    dims = {
        "hidden_dim": args.hidden_dim,
        "n_heads": args.n_heads,
        "n_layers": args.n_layers,
        "max_len": args.max_len,
        "pos_weight": pos_weight,
    }
    results = {}

    def fit(model, lr, epochs):
        trainer = Trainer(model, device=device, enable_logging=False)
        trainer.train(
            loaders["train"],
            val_dataloader=loaders["val"],
            epochs=epochs,
            optimizer_class=torch.optim.AdamW,
            optimizer_params={"lr": lr},
            max_grad_norm=args.max_grad_norm,
            monitor="loss",
            monitor_criterion="min",
            patience=args.patience,
        )
        return trainer

    # Teacher (vitals + notes), shared by all distilled students.
    teacher = None
    if report_teacher or any(lam > 0 for _, _, lam in experiments.values()):
        set_seed(seed)
        teacher = OCDistillTeacher(
            train,
            text_model_name=args.text_model,
            max_text_chunks=args.max_text_chunks,
            **dims,
        )
        trainer = fit(teacher, args.teacher_lr, args.teacher_epochs)
        if report_teacher:
            results["teacher (vitals + notes)"] = scores(
                trainer, loaders["test"], binary
            )
            print(f"  seed {seed} teacher: {results['teacher (vitals + notes)']}")

    # Stage 1 encoders, one per (similarity, gamma), shared across lambdas.
    encoders = {}
    code_similarity = None
    for name, (similarity, gamma, lam) in experiments.items():
        set_seed(seed)
        student = OCDistill(
            train,
            embedding_dim=args.embedding_dim,
            lambda_distill=lam,
            distill_temperature=args.temperature,
            **dims,
        )
        if similarity is not None:
            key = (similarity, gamma)
            if key not in encoders:
                if similarity == "ontology" and code_similarity is None:
                    code_similarity = code_similarity_matrix(
                        student.code_vocabulary(), code_paths
                    )
                student.to(device)
                student.pretrain(
                    loaders["pretrain"],
                    epochs=args.pretrain_epochs,
                    lr=args.pretrain_lr,
                    similarity=similarity,
                    gamma=gamma,
                    code_similarity=code_similarity,
                    verbose=False,
                )
                encoders[key] = copy.deepcopy(student.encoder.state_dict())
            student.encoder.load_state_dict(encoders[key])
        if lam > 0:
            student.set_teacher(teacher, cache_key="stay_id")
        trainer = fit(student, args.student_lr, args.student_epochs)
        results[name] = scores(trainer, loaders["test"], binary)
        print(f"  seed {seed} {name}: {results[name]}")
    return results


# ---------------------------------------------------------------------- #
# Main
# ---------------------------------------------------------------------- #
def summarize(all_results):
    """Mean and std over seeds of every (cohort, experiment, metric)."""
    table = {}
    for cohort, runs in all_results.items():
        for name in runs[0]:
            for metric in ("auroc", "auprc"):
                values = [run[name][metric] for run in runs]
                table.setdefault(cohort, {}).setdefault(name, {})[metric] = (
                    float(np.mean(values)),
                    float(np.std(values)),
                )
    return table


def to_markdown(table, args, sizes):
    lines = [
        f"# OC-Distill ablations ({args.task}, {len(args.seeds)} seeds)",
        "",
        "Test AUROC / AUPRC, mean ± std over patient splits.",
        "",
    ]
    for cohort, rows in table.items():
        n, pos = sizes[cohort]
        extra = f", {pos} positive" if pos is not None else ""
        lines += [
            f"## Cohort: {cohort} ({n} stays{extra})",
            "",
            "| Experiment | AUROC | AUPRC |",
            "|---|---|---|",
        ]
        for name, metrics in rows.items():
            auroc, auprc = metrics["auroc"], metrics["auprc"]
            lines.append(
                f"| {name} | {auroc[0]:.3f} ± {auroc[1]:.3f} "
                f"| {auprc[0]:.3f} ± {auprc[1]:.3f} |"
            )
        lines.append("")
    return "\n".join(lines)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", type=Path, default=None, help="MIMIC-III directory")
    p.add_argument("--download", action="store_true", help="download the data")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--output", type=Path, default=Path("oc_distill_results"))
    p.add_argument("--task", choices=("mortality", "los"), default="mortality")
    p.add_argument("--hours", type=int, default=48)
    p.add_argument("--note-source", choices=("auto", "notes", "pseudo"), default="auto")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument(
        "--ablations",
        nargs="+",
        default=["pretraining", "distillation", "gamma", "task"],
        choices=["pretraining", "distillation", "gamma", "task"],
    )
    p.add_argument("--text-model", default="emilyalsentzer/Bio_ClinicalBERT")
    p.add_argument("--max-text-chunks", type=int, default=4)
    p.add_argument("--hidden-dim", type=int, default=768)
    p.add_argument("--embedding-dim", type=int, default=768)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--max-len", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--pretrain-batch-size", type=int, default=4096)
    p.add_argument("--pretrain-epochs", type=int, default=200)
    p.add_argument("--pretrain-lr", type=float, default=1e-4)
    p.add_argument("--teacher-epochs", type=int, default=15)
    p.add_argument("--teacher-lr", type=float, default=5e-5)
    p.add_argument("--student-epochs", type=int, default=60)
    p.add_argument("--student-lr", type=float, default=5e-5)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-grad-norm", type=float, default=5.0)
    p.add_argument(
        "--quick",
        action="store_true",
        help="tiny models and few epochs, for a CPU smoke test",
    )
    args = p.parse_args()
    if args.quick:
        args.text_model = "google/bert_uncased_L-2_H-128_A-2"
        args.hidden_dim = args.embedding_dim = 32
        args.n_heads, args.n_layers, args.max_len = 2, 1, 128
        args.pretrain_epochs, args.teacher_epochs, args.student_epochs = 5, 2, 3
        args.seeds = args.seeds[:1]
    return args


def main():
    args = parse_args()
    os.environ.setdefault("TQDM_DISABLE", "1")
    if args.root is None:
        if not args.download:
            raise SystemExit("pass --root /path/to/mimic-iii or --download")
        args.root = download_data(args.data_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}; data: {args.root}")
    dataset = MIMIC3Dataset(
        root=str(args.root),
        tables=TABLES,
        cache_dir=None if args.cache_dir is None else str(args.cache_dir),
    )
    label_key = "mortality" if args.task == "mortality" else "los"
    code_paths = icd9_code_paths()

    # name -> (pretraining similarity or None, gamma, lambda_distill)
    full = ("ontology", 5.0, 2.0)
    main_experiments = {}
    if "pretraining" in args.ablations:
        main_experiments.update(
            {
                "no pretraining (unimodal transformer)": (None, 5.0, 0.0),
                "SimCLR pretraining": ("none", 5.0, 0.0),
                "flat-diagnosis pretraining": ("flat", 5.0, 0.0),
                "ontology pretraining": ("ontology", 5.0, 0.0),
            }
        )
    main_experiments["OC-Distill (ontology + distillation, paper)"] = full
    if "distillation" in args.ablations:
        main_experiments.update(
            {
                "ontology pretraining": ("ontology", 5.0, 0.0),
                "OC-Distill, lambda=0.5": ("ontology", 5.0, 0.5),
                "OC-Distill, lambda=5": ("ontology", 5.0, 5.0),
            }
        )
    if "gamma" in args.ablations:
        main_experiments.update(
            {
                "OC-Distill, gamma=1": ("ontology", 1.0, 2.0),
                "OC-Distill, gamma=10": ("ontology", 10.0, 2.0),
            }
        )

    # cohort -> (observation hours, single-stay rule, experiments, teacher row)
    cohorts = {
        f"{args.hours}h window, single-stay admissions": (
            args.hours,
            True,
            main_experiments,
            "distillation" in args.ablations,
        )
    }
    if "task" in args.ablations:
        task_experiments = {
            "no pretraining (unimodal transformer)": (None, 5.0, 0.0),
            "OC-Distill (ontology + distillation, paper)": full,
        }
        cohorts[f"{args.hours + 24}h window, single-stay admissions"] = (
            args.hours + 24,
            True,
            task_experiments,
            False,
        )
        cohorts[f"{args.hours}h window, all admissions"] = (
            args.hours,
            False,
            task_experiments,
            False,
        )

    all_results, sizes = {}, {}
    for cohort, (hours, single, experiments, report_teacher) in cohorts.items():
        task = make_task(args.task, hours, args.note_source, single)
        samples = dataset.set_task(task)
        labels = [label_of(s, label_key) for s in samples]
        sizes[cohort] = (
            len(samples),
            sum(labels) if args.task == "mortality" else None,
        )
        print(f"\n=== {cohort}: {sizes[cohort][0]} stays ===")
        all_results[cohort] = [
            run_cohort(
                samples,
                args,
                seed,
                experiments,
                report_teacher,
                label_key,
                device,
                code_paths,
            )
            for seed in args.seeds
        ]

    table = summarize(all_results)
    args.output.mkdir(parents=True, exist_ok=True)
    markdown = to_markdown(table, args, sizes)
    (args.output / "results.md").write_text(markdown, encoding="utf-8")
    (args.output / "results.json").write_text(
        json.dumps(
            {
                "config": {k: str(v) for k, v in vars(args).items()},
                "sizes": sizes,
                "runs": all_results,
                "summary": table,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\n" + markdown)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
