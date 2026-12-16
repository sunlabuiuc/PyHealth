# Contributor: Jiayin Liu (NetID: jiayin6)
# Paper: Diagnosing our datasets: How does my language model learn clinical
#   information? (Jia, Sontag and Agrawal, CHIL 2025)
# Paper link: https://arxiv.org/abs/2505.15024
# Description: Zero-training wrapper around a Hugging Face causal language
#   model that expands clinical jargon. It can add candidate senses from an
#   abbreviation inventory to the prompt (retrieval, E3), returns a
#   confidence for each answer (calibration, E4), and scores answers by
#   normalized string match with an optional pluggable judge.

"""Clinical jargon expansion with a causal language model."""

import csv
import logging
import math
import re
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import (
    Any,
)

import numpy as np
import torch

from ..datasets import SampleDataset
from .base_model import BaseModel

logger = logging.getLogger(__name__)

#: A judge gets ``(term, prompt, generation, accepted_answers)`` and returns
#: ``True`` (correct), ``False`` (incorrect) or ``None`` (no decision).
Judge = Callable[[str, str, str, Sequence[str]], bool | None]

_ANSWER_END = re.compile(r"\n|[;,](?=\s|$)|(?<!\.\w)\.(?=\s|$)")
_LEADING_FILLER = re.compile(
    r"^(?:(?:is|means|stands for|refers to|an abbreviation for|"
    r"the abbreviation for|short for|abbreviation for|the|a|an)\s+|[\s:\"'`\-]+)",
    re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    """Lowercases text and keeps only letters and digits, one space apart.

    Hyphens, dashes and slashes become spaces so ``"Standard-Deviation"``
    matches ``"standard deviation"``. Letters of any script are kept.

    Args:
        text: Any string.

    Returns:
        The normalized string.

    Examples:
        >>> normalize_text("  Red Cell Distribution Width-Standard Deviation!")
        'red cell distribution width standard deviation'
    """
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(
        character if unicodedata.category(character)[0] in "LN" else " "
        for character in text
    )
    return " ".join(text.split())


def answer_span(generation: str) -> tuple[int, int]:
    """Finds the first answer in a generation.

    Leading filler such as ``"is"``, ``"the"`` or a colon is skipped, and
    the answer ends at the first newline, or at a period, semicolon or comma
    followed by whitespace. A period inside or closing a dotted
    abbreviation, as in ``"q.d."``, does not end it.

    Args:
        generation: The model's continuation of the prompt.

    Returns:
        ``(start, end)`` character offsets of the first answer.

    Examples:
        >>> text = " the hypertension. In a clinical note"
        >>> start, end = answer_span(text)
        >>> text[start:end]
        'hypertension'
    """
    start = 0
    while True:
        match = _LEADING_FILLER.match(generation[start:])
        if match is None or not match.group(0):
            break
        start += match.end()
    end_match = _ANSWER_END.search(generation, start)
    end = end_match.start() if end_match else len(generation)
    return start, end


def first_answer(generation: str) -> str:
    """Returns the first answer in a generation, see :func:`answer_span`.

    Args:
        generation: The model's continuation of the prompt.

    Returns:
        The first answer, stripped.

    Examples:
        >>> first_answer(" as needed. In a clinical note, BID stands for")
        'as needed'
    """
    start, end = answer_span(generation)
    return generation[start:end].strip()


def accepted_answers(answer: str, expansion: str | None = None) -> list[str]:
    """Lists the normalized answers that count as correct.

    MedLingo's ``answer`` joins alternatives with ``" or "`` (e.g.
    ``"osmolarity or osmolality"``), so each part is accepted, as is the
    whole answer and MedLingo's ``word2`` expansion.

    Args:
        answer: MedLingo's reference ``answer``.
        expansion: MedLingo's ``word2``, if available.

    Returns:
        Unique non-empty normalized answers, longest first.

    Examples:
        >>> accepted_answers("osmolarity or osmolality")
        ['osmolarity or osmolality', 'osmolarity', 'osmolality']
    """
    candidates = [answer, *re.split(r"\s+or\s+", answer)]
    if expansion:
        candidates.append(expansion)
    normalized = []
    for candidate in candidates:
        text = normalize_text(candidate)
        if text and text not in normalized:
            normalized.append(text)
    return sorted(normalized, key=len, reverse=True)


def is_correct(prediction: str, accepted: Sequence[str]) -> bool:
    """Checks whether an answer contains an accepted expansion.

    Both sides are normalized with :func:`normalize_text`, and an accepted
    expansion must appear as whole words, so ``"hypertensions"`` does not
    match ``"hypertension"``.

    Args:
        prediction: The model's first answer.
        accepted: Accepted answers from :func:`accepted_answers`.

    Returns:
        ``True`` if any accepted answer appears in the prediction.

    Examples:
        >>> is_correct("As needed (pro re nata)", ["as needed"])
        True
        >>> is_correct("twice daily", ["as needed"])
        False
    """
    padded = f" {normalize_text(prediction)} "
    return any(f" {normalize_text(item)} " in padded for item in accepted if item)


class AbbreviationInventory:
    """Candidate senses of abbreviations, for retrieval at inference (E3).

    The inventory must be built independently of MedLingo's labels, for
    example from a public list of medical abbreviations (see
    ``examples/build_abbreviation_inventory.py``); otherwise retrieval
    would leak the answers.

    Lookup is exact first; if the exact spelling is missing, any entry with
    the same spelling up to case is used. Senses keep their inventory order.

    Args:
        senses: Map from abbreviation to its senses.

    Examples:
        >>> inventory = AbbreviationInventory(
        ...     {"PRN": ["as needed", "pro re nata"], "pt": ["patient"]}
        ... )
        >>> inventory.lookup("PT")
        ['patient']
        >>> inventory.lookup("HTN")
        []
    """

    def __init__(self, senses: dict[str, Sequence[str]]) -> None:
        self._exact: dict[str, list[str]] = {}
        self._folded: dict[str, list[str]] = defaultdict(list)
        for abbreviation, values in senses.items():
            unique = []
            for value in values:
                value = " ".join(str(value).split())
                if value and value not in unique:
                    unique.append(value)
            if not unique:
                continue
            self._exact[abbreviation] = unique
            folded = self._folded[abbreviation.casefold()]
            folded.extend(value for value in unique if value not in folded)

    @classmethod
    def from_csv(cls, path: str | Path) -> "AbbreviationInventory":
        """Reads an inventory CSV with ``abbreviation`` and ``sense`` columns.

        Each row is one sense; an abbreviation may have many rows. Other
        columns (such as ``source``) are ignored.

        Args:
            path: Path to the CSV.

        Returns:
            The inventory.

        Raises:
            ValueError: The CSV lacks ``abbreviation`` or ``sense``.

        Examples:
            >>> inventory = AbbreviationInventory.from_csv("inventory.csv")
            ... # doctest: +SKIP
        """
        senses: dict[str, list[str]] = defaultdict(list)
        with Path(path).open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            missing = {"abbreviation", "sense"} - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"Inventory {path} is missing columns {missing}")
            for row in reader:
                abbreviation = (row["abbreviation"] or "").strip()
                if abbreviation:
                    senses[abbreviation].append(row["sense"] or "")
        return cls(senses)

    def __len__(self) -> int:
        return len(self._exact)

    def lookup(self, term: str, limit: int | None = None) -> list[str]:
        """Returns the senses of a term.

        Args:
            term: The abbreviation as written in the note.
            limit: Maximum number of senses, or ``None`` for all.

        Returns:
            The senses, possibly empty.

        Examples:
            >>> AbbreviationInventory({"a": ["x", "y"]}).lookup("a", limit=1)
            ['x']
        """
        senses = self._exact.get(term) or self._folded.get(term.casefold(), [])
        return list(senses[:limit] if limit is not None else senses)


def add_candidates(prompt: str, term: str, candidates: Sequence[str]) -> str:
    """Puts retrieved candidate senses in front of a prompt.

    Args:
        prompt: The cloze prompt from the task.
        term: The jargon term.
        candidates: Candidate senses; if empty, the prompt is unchanged.

    Returns:
        The prompt with a line listing the candidates.

    Examples:
        >>> add_candidates("PRN stands for", "PRN", ["as needed", "pro re nata"])
        'Possible meanings of PRN: as needed; pro re nata.\\nPRN stands for'
    """
    if not candidates:
        return prompt
    return f"Possible meanings of {term}: {'; '.join(candidates)}.\n{prompt}"


class ClinicalJargonLLM(BaseModel):
    """Expands clinical jargon with a frozen causal language model.

    Built for :class:`~pyhealth.tasks.ClinicalJargonExpansion` on
    :class:`~pyhealth.datasets.MedLingoDataset`, reproducing the jargon
    experiments of `Jia, Sontag and Agrawal (2025)
    <https://arxiv.org/abs/2505.15024>`_. The model is not trained: each
    prompt is completed with greedy decoding and the first answer is scored.

    * **Retrieval (E3)**: with an :class:`AbbreviationInventory`, up to
      ``max_candidates`` senses of the term are listed before the prompt so
      the model can choose among them. Terms missing from the inventory get
      the plain prompt.
    * **Confidence (E4)**: the geometric mean probability of the tokens of
      the first answer, in ``[0, 1]``, returned as ``y_prob``.
    * **Scoring**: normalized string match (:func:`is_correct`) against the
      reference answer, its ``" or "`` alternatives and MedLingo's
      expansion. String match misses paraphrases, so an optional ``judge``
      re-checks answers it marks wrong, as the paper's LLM judges did;
      disagreements can then be settled by hand.

    Prompts are passed as raw text, without a chat template, as in the
    paper.

    Args:
        dataset: The task's sample dataset.
        model_name: Hugging Face model id, e.g.
            ``"allenai/OLMo-7B-0724-Instruct-hf"``. Ignored if
            ``language_model`` is given.
        language_model: An already loaded causal language model.
        tokenizer: Its tokenizer; required with ``language_model``.
        inventory: Abbreviation inventory for retrieval, or ``None``.
        max_candidates: Maximum senses added per term.
        judge: Optional callable that re-checks answers string match marks
            wrong.
        max_new_tokens: Tokens generated per prompt.
        torch_dtype: Data type for loading ``model_name``, e.g.
            ``torch.bfloat16``; ``"auto"`` uses the checkpoint's.

    Raises:
        ValueError: Neither ``model_name`` nor both ``language_model`` and
            ``tokenizer`` are given.

    Examples:
        >>> from pyhealth.datasets import MedLingoDataset, get_dataloader
        >>> from pyhealth.models import ClinicalJargonLLM
        >>> from pyhealth.tasks import ClinicalJargonExpansion
        >>> dataset = MedLingoDataset("/data/medlingo")  # doctest: +SKIP
        >>> samples = dataset.set_task(ClinicalJargonExpansion())
        ... # doctest: +SKIP
        >>> model = ClinicalJargonLLM(
        ...     samples, model_name="allenai/OLMo-7B-0724-Instruct-hf"
        ... )  # doctest: +SKIP
        >>> batch = next(iter(get_dataloader(samples, batch_size=8)))
        ... # doctest: +SKIP
        >>> output = model(**batch)  # doctest: +SKIP
        >>> output["y_true"].mean()  # doctest: +SKIP
    """

    def __init__(
        self,
        dataset: SampleDataset,
        model_name: str | None = None,
        language_model: torch.nn.Module | None = None,
        tokenizer: Any | None = None,
        inventory: AbbreviationInventory | None = None,
        max_candidates: int = 5,
        judge: Judge | None = None,
        max_new_tokens: int = 32,
        torch_dtype: str | torch.dtype = "auto",
    ) -> None:
        super().__init__(dataset=dataset)
        if language_model is None:
            if model_name is None:
                raise ValueError("Give model_name, or language_model and tokenizer")
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_name)
            language_model = AutoModelForCausalLM.from_pretrained(
                model_name, dtype=torch_dtype
            )
        elif tokenizer is None:
            raise ValueError("A tokenizer is required with language_model")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        self.language_model = language_model.eval()
        self.tokenizer = tokenizer
        self.inventory = inventory
        self.max_candidates = max_candidates
        self.judge = judge
        self.max_new_tokens = max_new_tokens
        for parameter in self.language_model.parameters():
            parameter.requires_grad_(False)

    @property
    def device(self) -> torch.device:
        """The device of the language model's parameters."""
        return next(self.language_model.parameters()).device

    def build_prompts(
        self, prompts: Sequence[str], terms: Sequence[str]
    ) -> tuple[list[str], list[list[str]]]:
        """Adds retrieved candidates to prompts when an inventory is set.

        Args:
            prompts: Prompts from the task.
            terms: The term of each prompt.

        Returns:
            The final prompts and the candidates added to each.

        Examples:
            >>> final, candidates = model.build_prompts(["PRN stands for"], ["PRN"])
            ... # doctest: +SKIP
        """
        if self.inventory is None:
            return list(prompts), [[] for _ in prompts]
        final, retrieved = [], []
        for prompt, term in zip(prompts, terms):
            candidates = self.inventory.lookup(term, limit=self.max_candidates)
            final.append(add_candidates(prompt, term, candidates))
            retrieved.append(candidates)
        return final, retrieved

    @torch.no_grad()
    def generate(self, prompts: Sequence[str]) -> tuple[list[str], list[float]]:
        """Completes prompts greedily and scores the first answer.

        Args:
            prompts: Final prompts.

        Returns:
            The generations and the confidence of each first answer: the
            geometric mean probability of its tokens.

        Examples:
            >>> texts, confidence = model.generate(["PRN stands for"])
            ... # doctest: +SKIP
        """
        encoded = self.tokenizer(list(prompts), return_tensors="pt", padding=True).to(
            self.device
        )
        output = self.language_model.generate(
            **encoded,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        new_tokens = output.sequences[:, encoded["input_ids"].shape[1] :]
        log_probs = self.language_model.compute_transition_scores(
            output.sequences, output.scores, normalize_logits=True
        )
        generations, confidences = [], []
        for tokens, token_log_probs in zip(new_tokens, log_probs):
            text = self.tokenizer.decode(tokens, skip_special_tokens=True)
            generations.append(text)
            count = self._answer_token_count(tokens, answer_span(text)[1])
            values = token_log_probs[:count].float()
            values = values[torch.isfinite(values)]
            confidence = math.exp(values.mean().item()) if len(values) else 0.0
            confidences.append(confidence)
        return generations, confidences

    def _answer_token_count(self, tokens: torch.Tensor, answer_end: int) -> int:
        """Number of leading tokens needed to cover the first answer."""
        for count in range(1, len(tokens) + 1):
            prefix = self.tokenizer.decode(tokens[:count], skip_special_tokens=True)
            if len(prefix) >= answer_end:
                return count
        return max(len(tokens), 1)

    def score(
        self,
        terms: Sequence[str],
        prompts: Sequence[str],
        generations: Sequence[str],
        answers: Sequence[str],
        expansions: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Scores generations by string match, then by the judge if set.

        Args:
            terms: Jargon terms.
            prompts: Final prompts.
            generations: Model generations.
            answers: Reference answers.
            expansions: MedLingo ``word2`` expansions, if available.

        Returns:
            For each item: ``first_answer``, ``string_match`` (bool),
            ``judge`` (bool or ``None``) and ``correct`` (string match, or
            the judge's decision when string match fails).

        Examples:
            >>> model.score(["PRN"], ["PRN stands for"], [" as needed."],
            ...             ["as needed"])[0]["correct"]  # doctest: +SKIP
            True
        """
        expansions = expansions or [None] * len(answers)
        results = []
        for term, prompt, generation, answer, expansion in zip(
            terms, prompts, generations, answers, expansions
        ):
            accepted = accepted_answers(answer, expansion)
            prediction = first_answer(generation)
            matched = is_correct(prediction, accepted)
            decision = None
            if not matched and self.judge is not None:
                decision = self.judge(term, prompt, generation, accepted)
            results.append(
                {
                    "first_answer": prediction,
                    "string_match": matched,
                    "judge": decision,
                    "correct": matched or bool(decision),
                }
            )
        return results

    def forward(
        self,
        prompt: Sequence[str],
        term: Sequence[str],
        answer: Sequence[str] | None = None,
        expansion: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Answers a batch of prompts.

        Args:
            prompt: Prompts from :class:`~pyhealth.tasks.ClinicalJargonExpansion`.
            term: The term of each prompt.
            answer: Reference answers; if given, answers are scored.
            expansion: MedLingo ``word2`` expansions.
            **kwargs: Other batch fields, ignored.

        Returns:
            ``y_prob``: confidence of each answer (float tensor).
            ``generations``, ``first_answers``, ``prompts`` and
            ``candidates`` (lists). With ``answer``, also ``y_true``
            (1.0 if correct, float tensor), ``string_match``, ``judge`` and
            ``loss`` (zero; the model is not trained).

        Examples:
            >>> output = model(prompt=["PRN stands for"], term=["PRN"],
            ...                answer=["as needed"])  # doctest: +SKIP
            >>> sorted(output)  # doctest: +SKIP
        """
        prompts, candidates = self.build_prompts(prompt, term)
        generations, confidences = self.generate(prompts)
        output: dict[str, Any] = {
            "y_prob": torch.tensor(confidences, dtype=torch.float32),
            "generations": generations,
            "first_answers": [first_answer(text) for text in generations],
            "prompts": prompts,
            "candidates": candidates,
        }
        if answer is not None:
            scores = self.score(term, prompts, generations, answer, expansion)
            output["y_true"] = torch.tensor([float(item["correct"]) for item in scores])
            output["string_match"] = [item["string_match"] for item in scores]
            output["judge"] = [item["judge"] for item in scores]
            output["loss"] = torch.zeros((), device=self.device)
        return output

    def predict(self, dataloader: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        """Runs the model over a dataloader and returns one record per item.

        Args:
            dataloader: Batches from :func:`~pyhealth.datasets.get_dataloader`.

        Returns:
            Records with ``item_id``, ``term``, ``prompt``, ``candidates``,
            ``retrieval_hit`` (whether a candidate is correct; ``None``
            without candidates), ``generation``, ``first_answer``,
            ``confidence``, ``string_match``, ``judge``, ``correct``,
            ``answer`` and ``expansion``.

        Examples:
            >>> records = model.predict(get_dataloader(samples, batch_size=8))
            ... # doctest: +SKIP
        """
        records = []
        for batch in dataloader:
            output = self(**batch)
            size = len(output["generations"])
            item_ids = batch.get("item_id", [None] * size)
            expansions = batch.get("expansion", [None] * size)
            for index in range(size):
                accepted = accepted_answers(batch["answer"][index], expansions[index])
                candidates = output["candidates"][index]
                records.append(
                    {
                        "item_id": _plain(item_ids[index]),
                        "term": batch["term"][index],
                        "prompt": output["prompts"][index],
                        "candidates": candidates,
                        "retrieval_hit": (
                            any(is_correct(c, accepted) for c in candidates)
                            if candidates
                            else None
                        ),
                        "generation": output["generations"][index],
                        "first_answer": output["first_answers"][index],
                        "confidence": float(output["y_prob"][index]),
                        "string_match": output["string_match"][index],
                        "judge": output["judge"][index],
                        "correct": bool(output["y_true"][index]),
                        "answer": batch["answer"][index],
                        "expansion": expansions[index],
                    }
                )
        return records


def _plain(value: Any) -> Any:
    """Turns a 0-d tensor into a Python number."""
    if isinstance(value, torch.Tensor):
        return value.item()
    return value


JUDGE_INSTRUCTIONS = (
    "You check answers to clinical abbreviation questions. Given the "
    "abbreviation, the model's output and the accepted expansions, decide "
    "whether the first expansion in the output names the same clinical "
    "concept as an accepted expansion. Synonyms, extra explanation and minor "
    "wording differences are fine. An output that only repeats the "
    "abbreviation, or whose first expansion differs, is wrong. Reply with "
    "exactly one word: Correct or Incorrect."
)


class PromptedJudge:
    """An LLM judge built from any text-completion function.

    It sends :data:`JUDGE_INSTRUCTIONS` as the system message and the item
    as the user message, and reads ``Correct`` or ``Incorrect`` from the
    reply. Any client works: pass a function that takes
    ``(system, user)`` and returns the reply text.

    Args:
        complete: Function from ``(system, user)`` to the reply text.

    Examples:
        >>> judge = PromptedJudge(lambda system, user: "Correct")
        >>> judge("PRN", "PRN stands for", " when needed", ["as needed"])
        True
    """

    def __init__(self, complete: Callable[[str, str], str]) -> None:
        self.complete = complete

    def __call__(
        self,
        term: str,
        prompt: str,
        generation: str,
        accepted: Sequence[str],
    ) -> bool | None:
        user = (
            f"Question:\n{prompt}\n\nAbbreviation: {term}\n\n"
            f"Model output:\n{generation.strip()}\n\n"
            f"Accepted expansions: {'; '.join(accepted)}"
        )
        try:
            reply = self.complete(JUDGE_INSTRUCTIONS, user).strip().lower()
        except Exception as error:  # noqa: BLE001 - a failed call is no decision
            logger.warning("Judge call failed for %s: %s", term, error)
            return None
        if reply.startswith("incorrect"):
            return False
        if reply.startswith("correct"):
            return True
        return None


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion.

    Args:
        successes: Number of correct answers.
        total: Number of answers.
        z: Normal quantile; 1.96 gives a 95% interval.

    Returns:
        ``(low, high)``.

    Examples:
        >>> low, high = wilson_interval(54, 100)
        >>> round(low, 2), round(high, 2)
        (0.44, 0.63)
    """
    if total == 0:
        return (0.0, 1.0)
    p = successes / total
    denominator = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return (max(0.0, centre - half), min(1.0, centre + half))


def expected_calibration_error(
    correct: Sequence[float], confidence: Sequence[float], bins: int = 10
) -> float:
    """Expected calibration error with equal-width confidence bins.

    .. math::

        \\mathrm{ECE} = \\sum_b \\frac{|B_b|}{n}
        \\left| \\mathrm{acc}(B_b) - \\mathrm{conf}(B_b) \\right|

    Args:
        correct: 1 for a correct answer, 0 otherwise.
        confidence: Confidence of each answer, in ``[0, 1]``.
        bins: Number of bins.

    Returns:
        The ECE, in ``[0, 1]``.

    Examples:
        >>> expected_calibration_error([1, 0], [1.0, 0.0])
        0.0
    """
    correct_array = np.asarray(correct, dtype=float)
    confidence_array = np.clip(np.asarray(confidence, dtype=float), 0.0, 1.0)
    bin_index = np.minimum((confidence_array * bins).astype(int), bins - 1)
    error = 0.0
    for value in range(bins):
        members = bin_index == value
        if members.any():
            gap = correct_array[members].mean() - confidence_array[members].mean()
            error += members.mean() * abs(gap)
    return float(error)


def selective_accuracy(
    correct: Sequence[float], confidence: Sequence[float], coverage: float
) -> float:
    """Accuracy of the most confident fraction of answers.

    Args:
        correct: 1 for a correct answer, 0 otherwise.
        confidence: Confidence of each answer.
        coverage: Fraction of answers kept, in ``(0, 1]``.

    Returns:
        Accuracy of the ``ceil(coverage * n)`` most confident answers.

    Examples:
        >>> selective_accuracy([1, 0, 1, 0], [0.9, 0.1, 0.8, 0.2], 0.5)
        1.0
    """
    correct_array = np.asarray(correct, dtype=float)
    order = np.argsort(-np.asarray(confidence, dtype=float), kind="stable")
    kept = max(1, math.ceil(coverage * len(order)))
    return float(correct_array[order[:kept]].mean())


def jargon_metrics(
    correct: Sequence[float],
    confidence: Sequence[float],
    bins: int = 10,
    coverages: Sequence[float] = (0.5, 0.8),
) -> dict[str, float]:
    """Accuracy, its 95% interval and calibration (E4) of jargon answers.

    Args:
        correct: 1 for a correct answer, 0 otherwise.
        confidence: Confidence of each answer.
        bins: Bins for the ECE.
        coverages: Coverages for selective accuracy.

    Returns:
        ``n``, ``accuracy``, ``ci_low``, ``ci_high``, ``ece``,
        ``mean_confidence`` and ``selective_accuracy@<coverage>``.

    Raises:
        ValueError: The inputs are empty or of different lengths.

    Examples:
        >>> metrics = jargon_metrics([1, 0, 1, 1], [0.9, 0.2, 0.7, 0.6])
        >>> metrics["accuracy"], metrics["selective_accuracy@0.5"]
        (0.75, 1.0)
    """
    if len(correct) == 0 or len(correct) != len(confidence):
        raise ValueError("correct and confidence must be non-empty, equal length")
    correct_array = np.asarray(correct, dtype=float)
    low, high = wilson_interval(int(correct_array.sum()), len(correct_array))
    metrics = {
        "n": float(len(correct_array)),
        "accuracy": float(correct_array.mean()),
        "ci_low": low,
        "ci_high": high,
        "ece": expected_calibration_error(correct, confidence, bins),
        "mean_confidence": float(np.mean(confidence)),
    }
    for coverage in coverages:
        metrics[f"selective_accuracy@{coverage:g}"] = selective_accuracy(
            correct, confidence, coverage
        )
    return metrics
