"""II-KEA next-visit diagnosis prediction on MIMIC-III or MIMIC-IV, end to end.

Contributor: Patthamon Charaschimpleekul (GitHub: PatthamonCharaschimpleekul)

Paper: Xiaoxue Han et al. No Black Boxes: Interpretable and Interactable
Predictive Healthcare with Knowledge-Enhanced Agentic Causal Discovery.
EMNLP 2025. https://arxiv.org/abs/2505.16288

Pipeline:
    1. Build one sample per patient with ``NextVisitDiagnosisPredictionMIMIC3``
       (or ``MIMIC4``): all admissions but the last as history, the ICD-9
       codes of the last admission as label (the paper's setting).
    2. Split by patient (the paper uses 6000/1900/1000 patients on
       MIMIC-III; the split ratios are a flag here).
    3. Count ``A_T`` and ``A_D`` on the training patients (``model.fit``).
    4. Evaluate the transition-matrix baseline (no LLM), then II-KEA with an
       LLM, on the test split: w-F1, R@10 and R@20.

Usage:
    # Offline smoke run on the MIMIC-III demo shipped with PyHealth, with a
    # fake LLM (a deterministic heuristic, not a model).
    python examples/diagnosis_prediction/ii_kea_mimic3.py --fake-llm

    # A real LLM behind an OpenAI-compatible endpoint on this machine:
    #   vllm serve Qwen/Qwen3-8B --port 8000
    python examples/diagnosis_prediction/ii_kea_mimic3.py \\
        --llm Qwen/Qwen3-8B --base-url http://localhost:8000/v1

    # Credentialed MIMIC-III, with a folder of text files as knowledge base
    # (for example Wikipedia pages of ICD-9 diseases, one file per page).
    python examples/diagnosis_prediction/ii_kea_mimic3.py \\
        --root /path/to/mimic-iii/1.4 --knowledge-dir /path/to/pages \\
        --llm Qwen/Qwen3-8B --base-url http://localhost:8000/v1

Data use: the PhysioNet credentialed data use agreement does not allow
sending MIMIC records to third-party online services. With ``--root``
pointing at credentialed data, this script only calls LLM servers on this
machine (``localhost``) unless you pass ``--allow-remote-llm`` for data you
are allowed to share (for example the open demo subsets).

The demo datasets have about a hundred patients, so the printed metrics are
noise; the demo run only shows that the pipeline works.
"""

import argparse
import json
import re
import urllib.parse
from pathlib import Path

from pyhealth.datasets import MIMIC3Dataset, MIMIC4EHRDataset, split_by_patient
from pyhealth.models import IIKEA, KeywordRetriever
from pyhealth.models.ii_kea import SEP_TOKEN
from pyhealth.tasks import (
    NextVisitDiagnosisPredictionMIMIC3,
    NextVisitDiagnosisPredictionMIMIC4,
)

RESOURCES = Path(__file__).resolve().parents[2] / "test-resources" / "core"
DEMO_ROOTS = {"mimic3": RESOURCES / "mimic3demo", "mimic4": RESOURCES / "mimic4demo"}


class FakeLLM:
    """A deterministic stand-in for an LLM, for offline runs.

    It links every candidate to the first historical code in the causal
    graph and predicts the history followed by the first candidates.
    """

    _CODES = re.compile(r"^- ([EV]?\d+)", re.MULTILINE)

    def __call__(self, system: str, prompt: str) -> str:
        if prompt.startswith("Write one search query"):
            return "disease causes complications"
        if prompt.startswith("Summarize the document"):
            return prompt.rsplit("Document:\n", 1)[-1][:300]
        sections = prompt.split("\n\n")
        history = self._codes_after(sections, "Diagnosis history:")
        candidates = self._codes_after(sections, "Candidate diseases:")
        if prompt.startswith(("Propose", "Below")):
            nodes = self._codes_after(sections, "Diseases:")
            root = nodes[0] if nodes else None
            return json.dumps({n: [root] if root and n != root else [] for n in nodes})
        predicted = history + candidates[:10]
        return f"{json.dumps(predicted)}\n{SEP_TOKEN}\nFake reasoning."

    def _codes_after(self, sections: list[str], header: str) -> list[str]:
        for section in sections:
            if section.startswith(header):
                return self._CODES.findall(section)
        return []


def is_local(url: str | None) -> bool:
    """Whether an endpoint URL points at this machine."""
    host = urllib.parse.urlparse(url or "").hostname or ""
    return host in ("localhost", "127.0.0.1", "::1", "0.0.0.0")


def make_llm(args, root_is_demo: bool):
    """Builds the LLM callable chosen on the command line (or None)."""
    if args.fake_llm:
        return FakeLLM()
    if not args.llm:
        return None
    if not (root_is_demo or is_local(args.base_url) or args.allow_remote_llm):
        raise SystemExit(
            "Refusing to send records from --root to a remote LLM: the "
            "PhysioNet data use agreement forbids sharing credentialed MIMIC "
            "data with online services. Serve the model on this machine "
            "(--base-url http://localhost:8000/v1) or, for data you may "
            "share, pass --allow-remote-llm."
        )
    from pyhealth.autoimprove import OpenAILLM

    return OpenAILLM(
        model=args.llm, base_url=args.base_url, max_tokens=args.max_new_tokens
    )


def load_samples(args):
    """Loads the dataset and builds the next-visit samples."""
    root = args.root or str(DEMO_ROOTS[args.dataset])
    if args.dataset == "mimic3":
        dataset = MIMIC3Dataset(root=root, tables=["diagnoses_icd"])
        task = NextVisitDiagnosisPredictionMIMIC3()
    else:
        dataset = MIMIC4EHRDataset(root=root, tables=["diagnoses_icd"])
        task = NextVisitDiagnosisPredictionMIMIC4()
    return dataset.set_task(task, num_workers=args.num_workers)


def load_retriever(knowledge_dir: str | None):
    """Builds a keyword retriever over the ``.txt`` files of a folder."""
    if not knowledge_dir:
        return None
    pages = [p.read_text(encoding="utf-8") for p in Path(knowledge_dir).glob("*.txt")]
    print(f"Knowledge base: {len(pages)} documents.")
    return KeywordRetriever(pages)


def summarize(name: str, scores: dict[str, float]) -> None:
    print(f"{name:<22}" + "  ".join(f"{k} {100 * v:6.2f}" for k, v in scores.items()))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", choices=("mimic3", "mimic4"), default="mimic3")
    parser.add_argument("--root", default=None, help="Dataset root (default: demo).")
    parser.add_argument("--split", type=float, nargs=3, default=(0.6, 0.2, 0.2))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.01)
    parser.add_argument("--max-candidates", type=int, default=50)
    parser.add_argument("--max-iterations", type=int, default=5)
    parser.add_argument("--knowledge-dir", default=None)
    parser.add_argument("--max-patients", type=int, default=None,
                        help="Predict only the first N test patients.")
    parser.add_argument("--output", default=None, help="Save predictions (JSON).")
    llm = parser.add_argument_group("LLM")
    llm.add_argument("--fake-llm", action="store_true")
    llm.add_argument("--llm", default=None, help="Model name on the endpoint.")
    llm.add_argument("--base-url", default=None)
    llm.add_argument("--max-new-tokens", type=int, default=4096)
    llm.add_argument("--allow-remote-llm", action="store_true")
    args = parser.parse_args()

    llm_fn = make_llm(args, root_is_demo=args.root is None)
    samples = load_samples(args)
    train, _, test = split_by_patient(samples, list(args.split), seed=args.seed)
    if args.max_patients is not None:
        test = test.subset(list(range(min(args.max_patients, len(test)))))
    print(f"Samples: {len(samples)} (train {len(train)}, test {len(test)})")

    model = IIKEA(
        samples,
        threshold=args.threshold,
        max_candidates=args.max_candidates,
        max_iterations=args.max_iterations,
        retriever=load_retriever(args.knowledge_dir),
    )
    model.fit(train)
    summarize("Transition baseline", model.evaluate(model.predict(test)))
    if llm_fn is None:
        print("No LLM given (--fake-llm or --llm): stopping after the baseline.")
        return
    predictions = model.predict(test, llm=llm_fn)
    summarize("II-KEA", model.evaluate(predictions))
    failed = sum(p.error is not None for p in predictions)
    print(f"LLM calls: {sum(p.n_llm_calls for p in predictions)}, failed: {failed}")
    if predictions:
        first = predictions[0]
        print(f"\nPatient {first.patient_id}: history {first.history}")
        print(f"Predicted: {first.predicted_codes}\nGraph: {first.causal_graph}")
        print(f"Explanation: {first.explanation}")
    if args.output:
        rows = [p.__dict__ for p in predictions]
        Path(args.output).write_text(json.dumps(rows, indent=1, default=str))
        print(f"Saved {len(rows)} predictions to {args.output}")


if __name__ == "__main__":
    main()
