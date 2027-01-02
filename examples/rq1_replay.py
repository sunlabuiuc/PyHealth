# Zhaojie Chai (ZhaojieC)
"""Reproduce BTY-82 diagnostics locally. Use only public demo 2.2 inputs."""

import argparse
import hashlib
import json
import logging
import os
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import torch

from examples import demo_lab_coverage as lab
from examples import los_lab_window as los
from examples import rq1_crosswalk, trained_cache
from examples.lab_benchmark import MODEL, LabBenchmark, key, require

REVISION = "bdf9147bab2855d3e117516849d450c6c1d7980f"


def version(files, lookup=None):
    """Bind replay to the vocabulary and contract used to build the lookup."""
    names = (
        "demo_lab_coverage",
        "lab_benchmark",
        "los_lab_window",
        "rq1_replay",
        "validate_lab_mapping",
    )
    parts = [Path(__file__).with_name(f"{n}.py") for n in names]
    digest = hashlib.sha256((REVISION + lab.MANIFEST).encode())
    sources = tuple(lab.digest(f) for f in files)
    if lookup is not None and lookup.source_digests != sources:
        raise ValueError("Lookup files changed after validation")
    for f in parts:
        digest.update(bytes.fromhex(lab.digest(f)))
    for source in sources:
        digest.update(bytes.fromhex(source))
    return digest.hexdigest()


def benchmark(
    data, native, view, output, kind=MODEL, lookup=None, reserved=(), files=()
):
    """Check a fresh native write, held-out denominators, cache hit and miss."""
    tag = version(files, lookup)
    rows, _ = data

    def no_load():
        raise RuntimeError("The saved result was not reused")

    def runner(source, ver):
        return LabBenchmark(source, ver, output, native, view, kind, lookup, reserved)

    ref = lab.panel(rows, lookup, reserved)
    bench = runner(lambda: data, tag)
    (result,) = bench.run().values()
    require(result.status == "success" and result.artifact is None)
    require(bench.rechecks == len(result.metrics) == 30)
    cold = runner(no_load, tag)
    (ev,) = cold.run_configs
    path = cold.run_output_dir(ev, output) / "result.json"
    require(path == output / native.task_name / kind / "result.json")
    check = lab.digest(path)
    require(cold.saved(ev, output) == result and cold.run() == {ev: result})
    require(not cold.calls and check == lab.digest(path))
    other = runner(no_load, tag + "-changed")
    (stale,) = other.run_configs
    require(other.saved(stale, output) is None)
    require(not any(p.name != "result.json" for p in path.parent.rglob("*")))
    for entry in ref:
        for field in lab.METRICS:
            m = result.metrics[key(entry["partition"], entry["fraction"], field)]
            require(abs(m["mean"] - entry[field]["seed_mean"]) < 5.1e-6)
            require(abs(m["std"] - entry[field]["population_sd"]) < 5.1e-6)


def run(args, work):
    demo = args.root
    manifest = demo.with_suffix(".txt")
    paths = los.files(demo, manifest)
    a = lab.extract(paths)
    w, count = los.extract(paths)
    los.audit(w)
    b = (
        w,
        {
            "landmarks": count,
            "windows": lab.redact(len(w)),
            "people": lab.redact(len(lab.index_of(w))),
            "observations": lab.redact(sum(len(r["events"]) for r in w)),
        },
    )
    cases = [
        (a, lab.TASK, "First 48h of admission, finite first cell"),
        (b, los.TASK, "Lab subset at ICU hour 24, native YAIB filters"),
    ]
    output = work / "leaderboard/research/rq1/mimic-iv-demo-2.2"
    status = {}
    for name in ("CLMBR", "HFEHR"):
        vocab = getattr(args, name.lower())
        contract = getattr(args, name.lower() + "_contract")
        require((vocab is None) == (contract is None))
        state, lookup, ids = lab.local(name, vocab, contract)
        if vocab is not None:
            require(lookup is not None and state == "local_file_user_attested")
            for data, task, view in cases:
                benchmark(
                    data,
                    task,
                    view,
                    output,
                    "local_" + name.lower(),
                    lookup,
                    ids,
                    (vocab, contract),
                )
        status[name] = state
    extra = {}
    for data, task, view in cases:
        benchmark(data, task, view, output)
        if args.crosswalk:
            extra[task.task_name] = rq1_crosswalk.audit(
                args.crosswalk, paths["d_labitems"], data[0]
            )
    evidence = {
        "revision": REVISION,
        "public_demo_manifest": lab.MANIFEST,
        "clinical_performance": None,
        "official_pretrained_weight_validation": None,
        "tokenizers": status,
        "text_encoder": "not_applicable_no_structured_lookup",
        "candidate_links": extra,
        "synthetic_pretraining_cache_control": trained_cache.run(demo),
    }
    (work / "audit.json").write_text(
        json.dumps(evidence, indent=2, allow_nan=False) + "\n"
    )
    require(
        len(list(work.rglob("result.json")))
        == 2 * (1 + sum(s == "local_file_user_attested" for s in status.values()))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--crosswalk", type=Path)
    for k in ("clmbr", "hfehr"):
        parser.add_argument("--" + k, type=Path)
        parser.add_argument("--" + k + "-contract", type=Path)
    args = parser.parse_args()
    if not __debug__ or args.output.exists() or args.output.is_symlink():
        sys.exit("Enable assertions and choose a new output path.")
    os.umask(0o077)
    torch.set_num_threads(1)
    logging.disable(logging.CRITICAL)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as folder:
        work = Path(folder) / "complete"
        work.mkdir()
        with (
            open(os.devnull, "w") as sink,
            redirect_stdout(sink),
            redirect_stderr(sink),
        ):
            run(args, work)
        require(not args.output.exists())
        work.rename(args.output)
    print("Validated and saved aggregate diagnostics.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001 - redact sensitive inputs
        # Report code locations only, never arguments, local inputs or records.
        import traceback

        print(
            type(exc).__name__,
            [
                (Path(t.filename).name, t.lineno)
                for t in traceback.extract_tb(exc.__traceback__)
            ],
        )
        raise SystemExit(1) from None
