"""VSAC value set completion: leakage, vote and title-matching ablations.

Author: Satvik Vejendla (NetID: satvikv2)
Paper: Retrieve, Then Classify: Corpus-Grounded Automation of Clinical Value
    Set Authoring (Mukherjee et al., 2026)
Paper link: https://arxiv.org/abs/2604.14616

Pipeline: VSACDataset -> build_retrieval_index (SapBERT titles and display
names) -> ValueSetCompletionExtended -> LightGBMModel (the paper's third
classifier) or RASCMLP -> threshold tuned for pair F1 on validation -> test
metrics: pair AUROC and average precision, and value-set precision, recall
and F1 (mean of per-set F1, the paper's number), where recall counts true
codes that retrieval never surfaced.

The paper reports no ablations. Each configuration below changes one
ValueSetCompletionExtended argument against ``paper`` (the paper's task):

- ``no_same_title`` (A1): skip retrieved value sets whose normalized title
  equals the target's. Many VSAC titles repeat across versions and
  publishers, and retrieval only skips the target itself, so a target can
  retrieve a near-copy of its own answer. If F1 drops a lot, part of the
  paper's gain comes from copies rather than from learning.
- ``no_near_dup`` (A1): skip neighbors with title similarity above 0.95,
  which also catches near-identical titles. Available but not in the
  results below: on the full corpus each configuration needs its own
  ~89 GB task cache, and ``no_same_title`` already answers the question.
- ``votes`` (A2): add the share of neighbors holding each candidate. The
  paper keeps only the best neighbor's score.
- ``title_match`` (A5): add the 20 corpus codes whose display names best
  match the title. Tests whether retrieval recall, the paper's bottleneck,
  can be raised without new retrieval models.
- ``combined``: all of the above except ``no_near_dup``.

Baselines that need no training, on the ``paper`` task: ``retrieval_only``
(every candidate, the paper's baseline) and ``vote_m`` (keep candidates
that at least m of the k neighbors hold, m tuned on validation).

``--train-fracs`` adds a learning curve (A4): the ``paper`` configuration
trained on a fraction of the training value sets (OID-hashed, so nested).
The paper argues that classifying a short candidate list needs little
data; this measures how F1 changes with training size.
``--lgb-train-frac`` caps LightGBM's share of training sets: its training
matrix is dense float32 (about 6 KB per pair), which on the full benchmark
needs more memory than a 32 GB machine has.

``--lgb-sweep`` (paper configuration only) is the model ablation: instead
of the runs above it fits LightGBM once per entry of ``LGB_SWEEP``, varying
one setting at a time against the defaults used everywhere else (63
leaves, learning rate 0.05, class-balanced weights, all columns), each on
the same ``--sweep-frac`` of training value sets.

Test results are also reported separately for targets that do and do not
have a same-title value set in the corpus, so the effect of A1 can be read
where it applies.

Usage:

    # Runs end to end on generated value sets with a stub encoder (CPU,
    # about a minute).
    python examples/vsac_value_set_completion_extended_lightgbm.py --synthetic

    # Real VSAC download (expansions/ + split_manifest.jsonl); needs a UMLS
    # license to download. SapBERT encoding wants a GPU. One configuration
    # per run keeps the task cache (about 90 GB per configuration) on disk.
    python examples/vsac_value_set_completion_extended_lightgbm.py \
        --root vsac_data --configs paper --models lightgbm rasc_mlp \
        --lgb-train-frac 0.25 --train-fracs 0.05 0.1 --epochs 4 --patience 2

Results go to ``--output`` as ``results.json`` and ``results.md``.

Results on VSAC (11,799 of the 11,803 release value sets; the rest are
versions VSAC no longer serves or not OIDs). 4.0M training, 0.9M validation
and 2.2M test pairs; 3,737 test value sets, 711 of them with a same-title
value set in the corpus. SapBERT, k=10, seed 0, one run each. LightGBM
trained on 25% of the training value sets (memory, see above); RASCMLP on
all of them for 4 epochs. F1 is the mean per-set F1, RR retrieval recall,
"copy" and "other" F1 on test sets with and without a same-title value set.

    config         model           P     R     F1    RR    copy  other AUROC AP
    paper (RASC paper, LightGBM)   .173  .316  .190  --    --    --    .745  .238
    paper          retrieval_only  .076  .556  .116  .556  .223  .091  --    --
    paper          vote_2          .113  .281  .129  .556  .225  .106  --    --
    paper          lightgbm        .159  .264  .169  .556  .569  .075  .746  .207
    paper          rasc_mlp        .177  .231  .168  .556  .546  .079  .771  .269
    no_same_title  lightgbm        .102  .247  .114  .488  .137  .108  .677  .109
    no_same_title  rasc_mlp        .113  .180  .103  .488  .123  .098  .735  .159
    votes          lightgbm        .174  .299  .184  .556  .579  .091  .748  .217
    title_match    lightgbm        .165  .288  .177  .628  .574  .083  .743  .192
    title_match    rasc_mlp        .182  .253  .174  .628  .553  .085  .796  .255
    combined       lightgbm        .136  .305  .139  .570  .158  .135  .697  .109
    combined       rasc_mlp        .157  .200  .129  .570  .152  .124  .761  .194

Learning curve (``paper``): LightGBM F1 .159, .152 and .169 with 5%, 10%
and 25% of the training value sets; RASCMLP .157, .155 and .168 with 5%,
10% and 100%.

LightGBM hyperparameter sweep (``--lgb-sweep --sweep-frac 0.1``, paper
configuration, 10% of the training value sets, one setting changed at a
time):

    setting          P     R     F1    copy  other AUROC AP
    default          .146  .220  .152  .574  .053  .730  .205
    num_leaves=15    .127  .189  .134  .555  .035  .736  .212
    num_leaves=255   .168  .272  .172  .560  .080  .717  .159
    lr=0.2           .124  .209  .133  .528  .040  .679  .125
    colsample=0.3    .149  .245  .152  .528  .064  .718  .188
    unweighted       .156  .254  .163  .578  .066  .730  .223

Findings:

- The pipeline reproduces the paper's LightGBM AUROC (.746 vs .745); F1 is
  .02 lower, with a quarter of the training data.
- The gain over retrieval comes from the 19% of targets with a same-title
  value set: F1 .57 there against .075 elsewhere, which is below the
  retrieval-only (.091) and vote (.106) baselines on the same targets.
- Skipping same-title neighbors lowers retrieval recall on those targets
  from .90 to .55 and overall F1 from .169 to .114 (LightGBM), below the
  vote baseline. The paper's protocol therefore partly measures how often
  a near-copy of the answer is in the corpus.
- Matching the title to code display names raises retrieval recall from
  .556 to .628 and F1 a little (.169 to .177 LightGBM); without same-title
  neighbors it raises F1 from .114 to .139.
- The vote input raises LightGBM F1 from .169 to .184, and on targets
  without a same-title set from .075 to .091.
- F1 barely changes with training size, in line with the paper's claim.
- Hyperparameters move F1 between .133 and .172. Larger trees (255
  leaves) give the best F1 but the lowest AP; a higher learning rate is
  worst on every metric; class weighting, which the paper uses, does not
  help here. No setting lifts F1 on targets without a same-title value
  set above the vote baseline (.106), so tuning does not remove the
  dependence on copies.
- The synthetic run (``--synthetic``) only checks that the pipeline runs.
"""

import argparse
import json
import random
import shutil
import tempfile
import zlib
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from pyhealth.datasets import VSACDataset, get_dataloader
from pyhealth.metrics import best_f1_threshold, value_set_scores, value_set_summary
from pyhealth.models import RASCMLP, LightGBMModel
from pyhealth.tasks import ValueSetCompletionExtended, build_retrieval_index
from pyhealth.tasks.value_set_completion import FEATURES, sapbert_encoder
from pyhealth.tasks.value_set_completion_extended import (
    EXTRA_FEATURES,
    normalize_title,
)
from pyhealth.trainer import Trainer

# Configuration name -> ValueSetCompletionExtended arguments besides k.
CONFIGS: dict[str, dict[str, Any]] = {
    "paper": {},
    "no_same_title": {"exclude_same_title": True},
    "no_near_dup": {"max_neighbor_score": 0.95},
    "votes": {"features": (*FEATURES, "votes")},
    "title_match": {
        "title_match_n": 20,
        "features": (*FEATURES, "title_match_score", "from_retrieval"),
    },
    "combined": {
        "exclude_same_title": True,
        "title_match_n": 20,
        "features": (*FEATURES, *EXTRA_FEATURES),
    },
}
MODELS = ("lightgbm", "rasc_mlp")

# --lgb-sweep: LightGBM settings varied one at a time against "default"
# (63 leaves, learning rate 0.05, class-balanced weights, all columns).
LGB_SWEEP: dict[str, dict[str, Any]] = {
    "default": {},
    "num_leaves=15": {"num_leaves": 15},
    "num_leaves=255": {"num_leaves": 255},
    "lr=0.2": {"learning_rate": 0.2},
    "colsample=0.3": {"colsample_bytree": 0.3},
    "unweighted": {"scale_pos_weight": None},
}

# ---------------------------------------------------------------------------
# Synthetic corpus
# ---------------------------------------------------------------------------
SNOMED = "http://snomed.info/sct"
LOINC = "http://loinc.org"
RXNORM = "http://www.nlm.nih.gov/research/umls/rxnorm"
ASPECTS = (("disorder", SNOMED), ("lab", LOINC), ("medication", RXNORM))
TOPICS = (
    "asthma", "diabetes", "hypertension", "sepsis", "stroke", "anemia",
    "migraine", "obesity", "pneumonia", "hepatitis", "lupus", "gout",
)  # fmt: skip
SPLITS = ("train", "train", "train", "val", "test")


def stub_encoder(texts: Sequence[str]) -> np.ndarray:
    """Unit-norm bag-of-words hashing encoder; stands in for SapBERT.

    Args:
        texts: Texts to encode.

    Returns:
        A float32 array of shape ``(len(texts), 64)``.
    """
    vecs = np.zeros((len(texts), 64), dtype=np.float32)
    for i, text in enumerate(texts):
        for word in normalize_title(text).split():
            vecs[i, zlib.crc32(word.encode()) % 64] += 1.0
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.where(norms == 0, 1.0, norms)


def write_synthetic(root: Path, seed: int = 0) -> None:
    """Writes a synthetic VSAC download with duplicate titles.

    Each value set covers one topic and one aspect (disorder, lab or
    medication) and draws its codes from that topic-aspect's pool of 30.
    Titles are ``"<topic> <aspect> <id>"`` and display names
    ``"<topic> <aspect> <id>"``, so similar titles share codes. For every
    topic and aspect, one of the five value sets also has a "republished"
    copy outside the splits, with the same title and 80% of its codes, the
    leakage A1 removes. 180 split value sets (108 train, 36 val, 36 test)
    plus 36 copies.

    Args:
        root: Output directory; gets ``expansions/`` and
            ``split_manifest.jsonl``.
        seed: Random seed.
    """
    rng = random.Random(seed)
    exp_dir = root / "expansions"
    exp_dir.mkdir(parents=True)
    manifest = []

    def write(oid: str, title: str, system: str, members: list, split: str) -> None:
        resource = {
            "resourceType": "ValueSet",
            "id": oid,
            "title": title,
            "version": oid.rsplit("-", 1)[1],
            "expansion": {
                "total": len(members),
                "contains": [
                    {"system": system, "code": code, "display": display}
                    for code, display in members
                ],
            },
        }
        (exp_dir / f"{oid}.json").write_text(json.dumps(resource))
        manifest.append(
            {"oid": oid, "split": split, "type": "", "publisher": "Synthetic"}
        )

    for t, topic in enumerate(TOPICS):
        for a, (word, system) in enumerate(ASPECTS):
            pool = [
                (f"{t}{a}{c:02d}", f"{topic} {word} c{t}x{a}x{c}") for c in range(30)
            ]
            copied = rng.randrange(len(SPLITS))
            for v, split in enumerate(SPLITS):
                title = f"{topic} {word} v{t}x{a}x{v}"
                members = rng.sample(pool, rng.randint(8, 20))
                write(f"9.{t}.{a}.{v}-20240101", title, system, members, split)
                if v == copied:
                    kept = members[: max(3, int(0.8 * len(members)))]
                    write(f"9.{t}.{a}.{v}-20250101", title, system, kept, "corpus")
    (root / "split_manifest.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in manifest)
    )


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------
def collect(
    dataset: Any, model: torch.nn.Module | None, batch_size: int
) -> pd.DataFrame:
    """Labels, identifiers and (optionally) predictions of every pair.

    Args:
        dataset: A sample dataset from ValueSetCompletionExtended.
        model: A fitted model, or None to skip predictions.
        batch_size: Pairs per batch.

    Returns:
        Columns ``set_id``, ``code``, ``n_true_codes``, ``n_votes``,
        ``y_true`` and, with a model, ``y_prob``.
    """
    parts: dict[str, list] = defaultdict(list)
    if model is not None:
        model.eval()
    for batch in get_dataloader(dataset, batch_size):
        parts["set_id"] += list(batch["patient_id"])
        parts["code"] += list(batch["code"])
        parts["n_true_codes"] += [int(n) for n in batch["n_true_codes"]]
        parts["n_votes"] += [int(n) for n in batch["n_votes"]]
        parts["y_true"] += [int(y) for y in batch["label"].reshape(-1)]
        if model is not None:
            with torch.no_grad():
                prob = model(**batch)["y_prob"]
            parts["y_prob"] += prob.detach().cpu().reshape(-1).tolist()
    return pd.DataFrame(parts)


def per_set(pairs: pd.DataFrame, score: str, threshold: float) -> pd.DataFrame:
    """Value-set scores of pairs at a threshold on one score column.

    Args:
        pairs: From :func:`collect`.
        score: Column used as the prediction score.
        threshold: Predict a code when ``score >= threshold``.

    Returns:
        :func:`~pyhealth.metrics.value_set_scores` output.
    """
    return value_set_scores(
        pairs["set_id"],
        pairs["code"],
        pairs["y_true"],
        pairs[score].astype(float),
        pairs["n_true_codes"],
        threshold,
    )


def summarize(
    scores: pd.DataFrame, copied: set[str], pairs: pd.DataFrame | None = None
) -> dict[str, Any]:
    """Overall and stratified value-set metrics, plus pair metrics.

    Args:
        scores: Per-set scores on the test split.
        copied: Value sets with a same-title value set in the corpus.
        pairs: Test pairs with ``y_prob``, for pair AUROC and AP.

    Returns:
        A result record.
    """
    has_copy = scores["set_id"].isin(copied)
    record: dict[str, Any] = {
        "all": value_set_summary(scores),
        "with_same_title": value_set_summary(scores[has_copy]),
        "without_same_title": value_set_summary(scores[~has_copy]),
    }
    if pairs is not None and pairs["y_true"].nunique() == 2:
        record["pair_auroc"] = roc_auc_score(pairs["y_true"], pairs["y_prob"])
        record["pair_ap"] = average_precision_score(pairs["y_true"], pairs["y_prob"])
    return record


def train_subset(train: Any, frac: float) -> Any:
    """Keeps the samples of an OID-hashed fraction of the training sets.

    Args:
        train: The training sample dataset.
        frac: Fraction of value sets kept, in ``(0, 1]``.

    Returns:
        ``train`` itself for ``frac >= 1``, else a subset.
    """
    if frac >= 1.0:
        return train
    cutoff = int(frac * 2**32)
    keep = [
        i
        for i, sample in enumerate(train)
        if zlib.crc32(sample["patient_id"].encode()) < cutoff
    ]
    return train.subset(keep)


def fit_model(
    name: str,
    train: Any,
    val: Any,
    args: argparse.Namespace,
    lgb_overrides: dict[str, Any] | None = None,
) -> torch.nn.Module:
    """Fits LightGBM or trains RASCMLP.

    Args:
        name: One of ``MODELS``.
        train: Training samples.
        val: Validation samples, for early stopping.
        args: Parsed command-line arguments.
        lgb_overrides: LightGBM arguments that replace the defaults below,
            e.g. an entry of ``LGB_SWEEP``.

    Returns:
        The fitted model.
    """
    torch.manual_seed(args.seed)
    if name == "lightgbm":
        params: dict[str, Any] = {
            "n_estimators": args.n_estimators,
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_child_samples": args.min_child_samples,
            "scale_pos_weight": "balanced",
            "early_stopping_rounds": 30,
            "eval_metric": "average_precision",
            "random_state": args.seed,
            **(lgb_overrides or {}),
        }
        model = LightGBMModel(train, **params)
        return model.fit(
            get_dataloader(train, args.batch_size),
            get_dataloader(val, args.batch_size),
        )
    model = RASCMLP(train)
    trainer = Trainer(model, metrics=["pr_auc"], device=args.device)
    trainer.train(
        train_dataloader=get_dataloader(
            train, args.batch_size, shuffle=True, seed=args.seed
        ),
        val_dataloader=get_dataloader(val, args.batch_size),
        epochs=args.epochs,
        optimizer_class=torch.optim.AdamW,
        optimizer_params={"lr": 3e-4},
        weight_decay=1e-4,
        monitor="pr_auc",
        patience=args.patience,
    )
    return model


def evaluate(
    model: torch.nn.Module,
    val: Any,
    test: Any,
    copied: set[str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Tunes the threshold on validation and scores the test split.

    Args:
        model: A fitted model.
        val: Validation samples.
        test: Test samples.
        copied: Value sets with a same-title value set in the corpus.
        args: Parsed command-line arguments.

    Returns:
        A :func:`summarize` record for the test split.
    """
    val_pred = collect(val, model, args.batch_size)
    threshold = best_f1_threshold(val_pred["y_true"], val_pred["y_prob"])
    test_pred = collect(test, model, args.batch_size)
    scores = per_set(test_pred, "y_prob", threshold)
    return summarize(scores, copied, test_pred)


def run_config(
    config: str,
    dataset: VSACDataset,
    index_dir: str,
    copied: set[str],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    """Builds one task configuration and evaluates every model on it.

    Args:
        config: Key of ``CONFIGS``.
        dataset: The VSAC dataset.
        index_dir: Retrieval index directory.
        copied: Value sets with a same-title value set in the corpus.
        args: Parsed command-line arguments.

    Returns:
        One result record per model (and per baseline and training fraction
        for ``paper``).
    """
    task = ValueSetCompletionExtended(index_dir, k=args.k, **CONFIGS[config])
    train, val, test = dataset.set_task(
        task, num_workers=args.num_workers, split=dataset.manifest_split()
    )
    val_pairs = collect(val, None, args.batch_size)
    test_pairs = collect(test, None, args.batch_size)
    records = []

    if config == "paper":
        scores = per_set(test_pairs.assign(all=1.0), "all", 1.0)
        records.append({"model": "retrieval_only", **summarize(scores, copied)})
        best_m = max(
            range(1, args.k + 1),
            key=lambda m: value_set_summary(per_set(val_pairs, "n_votes", m))[
                "mean_f1"
            ],
        )
        scores = per_set(test_pairs, "n_votes", best_m)
        records.append({"model": f"vote_{best_m}", **summarize(scores, copied)})

    if args.lgb_sweep:
        # Hyperparameter ablation instead of the model runs below; every
        # setting trains on the same --sweep-frac of training value sets.
        subset = train_subset(train, args.sweep_frac)
        for label, overrides in LGB_SWEEP.items():
            model = fit_model("lightgbm", subset, val, args, overrides)
            name = f"lightgbm[{label}]@{args.sweep_frac:g}"
            records.append({"model": name, **evaluate(model, val, test, copied, args)})
        for record in records:
            record.update(config=config, n_test_pairs=len(test_pairs))
        return records

    for name in args.models:
        # LightGBM's dense training matrix may not fit in memory on the full
        # benchmark, so --lgb-train-frac caps its share of training sets.
        full = args.lgb_train_frac if name == "lightgbm" else 1.0
        fracs = args.train_fracs if config == "paper" else []
        for frac in sorted({f for f in fracs if f < full} | {full}):
            model = fit_model(name, train_subset(train, frac), val, args)
            label = name if frac >= 1.0 else f"{name}@{frac:g}"
            records.append({"model": label, **evaluate(model, val, test, copied, args)})
    for record in records:
        record.update(config=config, n_test_pairs=len(test_pairs))
    return records


def same_title_sets(index_dir: str) -> set[str]:
    """Value sets that share their normalized title with another indexed set.

    Args:
        index_dir: Retrieval index directory.

    Returns:
        The set of OIDs.
    """
    titles = pl.read_parquet(Path(index_dir) / "titles.parquet")
    groups: dict[str, list[str]] = defaultdict(list)
    for oid, title in zip(titles["oid"], titles["title"]):
        groups[normalize_title(title)].append(oid)
    return {oid for oids in groups.values() if len(oids) > 1 for oid in oids}


def write_report(records: list[dict[str, Any]], output: Path) -> str:
    """Writes ``results.json`` and a Markdown table.

    Args:
        records: Result records.
        output: Output directory.

    Returns:
        The Markdown table.
    """
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(records, indent=2, default=str))

    def fmt(value: float | None) -> str:
        return "--" if value is None or np.isnan(value) else f"{value:.3f}"

    lines = [
        (
            "| config | model | P | R | F1 | RR | F1 (same title) | F1 (other) "
            "| AUROC | AP |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in records:
        a = r["all"]
        lines.append(
            f"| {r['config']} | {r['model']} | {fmt(a['macro_precision'])} "
            f"| {fmt(a['macro_recall'])} | {fmt(a['mean_f1'])} "
            f"| {fmt(a['retrieval_recall'])} "
            f"| {fmt(r['with_same_title']['mean_f1'])} "
            f"| {fmt(r['without_same_title']['mean_f1'])} "
            f"| {fmt(r.get('pair_auroc'))} | {fmt(r.get('pair_ap'))} |"
        )
    table = "\n".join(lines) + "\n"
    (output / "results.md").write_text(table)
    return table


def main() -> None:
    """Parses arguments, builds the index if needed and runs every config."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", help="VSAC download (expansions/ + manifest)")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--index-dir", help="Reuse or write the retrieval index")
    parser.add_argument("--cache-dir", help="PyHealth cache directory")
    parser.add_argument("--output", default="vsac_extended_results")
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS))
    parser.add_argument("--models", nargs="+", default=["lightgbm"])
    parser.add_argument("--train-fracs", nargs="*", type=float, default=[])
    parser.add_argument("--lgb-train-frac", type=float, default=1.0)
    parser.add_argument("--lgb-sweep", action="store_true")
    parser.add_argument("--sweep-frac", type=float, default=1.0)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--max-k", type=int, default=40)
    parser.add_argument("--n-estimators", type=int, default=1000)
    parser.add_argument("--min-child-samples", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    bad = (set(args.configs) - set(CONFIGS)) | (set(args.models) - set(MODELS))
    if bad or not (args.root or args.synthetic):
        parser.error(
            f"need --root or --synthetic; configs {list(CONFIGS)}, "
            f"models {list(MODELS)}"
        )
    fracs = [*args.train_fracs, args.lgb_train_frac, args.sweep_frac]
    if any(not 0.0 < f <= 1.0 for f in fracs):
        parser.error("--train-fracs, --lgb-train-frac, --sweep-frac: (0, 1].")
    if args.lgb_sweep and args.configs != ["paper"]:
        parser.error("--lgb-sweep runs on the paper configuration only.")

    work = Path(tempfile.mkdtemp()) if args.synthetic else None
    if work is not None:
        write_synthetic(work / "vsac", seed=args.seed)
        args.root = str(work / "vsac")
        args.cache_dir = str(work / "cache")
        args.index_dir = args.index_dir or str(work / "index")
        args.k, args.max_k = min(args.k, 5), min(args.max_k, 15)
        args.n_estimators = min(args.n_estimators, 300)
        args.min_child_samples = min(args.min_child_samples, 5)
        args.epochs, args.batch_size = min(args.epochs, 10), min(args.batch_size, 256)
        args.train_fracs = args.train_fracs or [0.25, 0.5]

    try:
        dataset = VSACDataset(root=args.root, cache_dir=args.cache_dir)
        index_dir = args.index_dir or str(Path(args.output) / "index")
        if not (Path(index_dir) / "meta.json").exists():
            encoder = stub_encoder if args.synthetic else sapbert_encoder()
            # Every set is a retrieval source, as in the paper; retrieval
            # never returns the target itself.
            build_retrieval_index(dataset, encoder, index_dir, max_k=args.max_k)
        copied = same_title_sets(index_dir)
        records = []
        for config in args.configs:
            records += run_config(config, dataset, index_dir, copied, args)
            write_report(records, Path(args.output))
        print(write_report(records, Path(args.output)))
    finally:
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
