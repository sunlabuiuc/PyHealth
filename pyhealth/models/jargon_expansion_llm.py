# Contributor: Angel Martinez Romero (angel12@illinois.edu)
# Paper: Diagnosing our datasets: How does my language model learn clinical
#   information? (Jia, Sontag and Agrawal, CHIL 2025)
# Paper link: https://arxiv.org/abs/2505.15024
# Description: Wraps a Hugging Face causal language model to expand clinical
#   jargon, with string-match scoring, an optional LLM judge, and a
#   sequence-probability confidence score for calibration analysis.

"""Clinical jargon expansion with a causal language model."""

import re
import unicodedata
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch

from ..datasets import SampleDataset
from ..metrics.calibration import ece_confidence_binary
from .base_model import BaseModel

JudgeFunction = Callable[[str, str, str, str], bool]

ARTICLES = {"a", "an", "the"}
LEADING_FILLER_WORD = re.compile(r"^(?:is|means|refers to|=|:|-)\s+", re.IGNORECASE)
LEADING_LIST_MARKER = re.compile(r"^[a-z0-9][).]\s+", re.IGNORECASE)
ANSWER_END = re.compile(r"\n|\.(?:\s|$)|[,;(]")
CLOSING_QUOTE_FOR = {
    '"': '"',
    "'": "'",
    "`": "`",
    "\N{LEFT DOUBLE QUOTATION MARK}": "\N{RIGHT DOUBLE QUOTATION MARK}",
    "\N{LEFT SINGLE QUOTATION MARK}": "\N{RIGHT SINGLE QUOTATION MARK}",
}
QUOTE_CHARACTERS = "".join(CLOSING_QUOTE_FOR) + "".join(CLOSING_QUOTE_FOR.values())


def normalize_expansion(text: str) -> str:
    """Normalizes an expansion for string comparison.

    Lowercases, folds accents and curly quotes, turns punctuation and
    hyphens into spaces while keeping letters from any script, drops the
    articles *a*, *an* and *the*, and collapses whitespace.

    Args:
        text: An expansion or a model answer.

    Returns:
        The normalized text.

    Examples:
        >>> from pyhealth.models.jargon_expansion_llm import normalize_expansion
        >>> normalize_expansion("The Extra-ocular Movements, intact.")
        'extra ocular movements intact'
        >>> normalize_expansion("β-agonist")
        'β agonist'
    """
    folded = unicodedata.normalize("NFKD", text)
    folded = "".join(char for char in folded if not unicodedata.combining(char))
    folded = re.sub(r"[\W_]+", " ", folded.lower())
    words = [word for word in folded.split() if word not in ARTICLES]
    return " ".join(words)


def strip_leading_filler(text: str) -> str:
    """Removes leading filler words and list markers, however many there are.

    Args:
        text: A completion, already stripped of surrounding spaces.

    Returns:
        The text without leading *is*, *means*, *refers to*, ``=``, ``:``,
        ``-`` or list markers such as ``a)`` and ``1.``.

    Examples:
        >>> from pyhealth.models.jargon_expansion_llm import strip_leading_filler
        >>> strip_leading_filler(": a) means as needed")
        'as needed'
    """
    while True:
        shorter = LEADING_FILLER_WORD.sub("", text).strip()
        shorter = LEADING_LIST_MARKER.sub("", shorter).strip()
        if shorter == text:
            return text
        text = shorter


def first_mention(generated_text: str) -> str:
    """Extracts the first answer from a free-text completion.

    The paper judges only the first expansion a model writes. This drops
    leading filler such as *is*, *means*, a colon or a list marker like
    ``a)``. When the answer opens with a quote it keeps the quoted text;
    otherwise it keeps the text up to the first line break, sentence end,
    comma, semicolon or opening parenthesis. The result is always a
    substring of the completion.

    Args:
        generated_text: The model's completion after the prompt.

    Returns:
        The first answer, stripped of quotes, spaces and final punctuation.

    Examples:
        >>> from pyhealth.models.jargon_expansion_llm import first_mention
        >>> first_mention(' "as needed". In a clinical note, BID stands for')
        'as needed'
        >>> first_mention(" means hypertension (high blood pressure)")
        'hypertension'
        >>> first_mention(':\\n\\na) High blood pressure\\nb) High cholesterol')
        'High blood pressure'
        >>> first_mention(' "principled" or "principledness."')
        'principled'
    """
    text = strip_leading_filler(generated_text.strip())
    if text and text[0] in CLOSING_QUOTE_FOR:
        closing_index = text.find(CLOSING_QUOTE_FOR[text[0]], 1)
        if closing_index > 0:
            text = text[1:closing_index]
    answer_end = ANSWER_END.search(text)
    if answer_end is not None:
        text = text[: answer_end.start()]
    return text.strip().strip(QUOTE_CHARACTERS).rstrip(".!?:").strip()


def expansion_matches(answer: str, accepted_expansions: Sequence[str]) -> bool:
    """Checks whether an answer contains one of the accepted expansions.

    Both sides are normalized with :func:`normalize_expansion`, and the
    answer counts as correct when a normalized accepted expansion appears in
    it as a whole-word phrase.

    Args:
        answer: The first answer, usually from :func:`first_mention`.
        accepted_expansions: Expansions that count as correct.

    Returns:
        ``True`` when the answer matches an accepted expansion.

    Examples:
        >>> from pyhealth.models.jargon_expansion_llm import expansion_matches
        >>> expansion_matches("As-needed", ["as needed"])
        True
        >>> expansion_matches("twice a day", ["as needed"])
        False
    """
    normalized_answer = f" {normalize_expansion(answer)} "
    for expansion in accepted_expansions:
        normalized_expansion = normalize_expansion(expansion)
        if normalized_expansion and f" {normalized_expansion} " in normalized_answer:
            return True
    return False


class JargonExpansionLLM(BaseModel):
    """Expands clinical jargon with a Hugging Face causal language model.

    Reproduces the MedLingo evaluation of `Jia, Sontag and Agrawal (2025)
    <https://arxiv.org/abs/2505.15024>`_: the model completes each prompt of
    :class:`~pyhealth.tasks.ClinicalJargonExpansion` with greedy decoding,
    on the raw prompt text without a chat template, as the paper did. The
    first answer in the completion is scored against the accepted
    expansions by normalized string matching. Answers that do not match can
    be passed to an optional ``judge`` (for example an LLM judge), mirroring
    the paper's LLM-as-a-judge protocol.

    Each answer also gets a confidence, the geometric mean probability of
    its tokens under the model, which :func:`jargon_expansion_metrics` uses
    for calibration and selective accuracy (an extension not in the paper).

    The model is for inference only; it has no loss and is not trained.

    Args:
        dataset: Optional :class:`~pyhealth.datasets.SampleDataset` from
            :class:`~pyhealth.tasks.ClinicalJargonExpansion`.
        model_name: Hugging Face model id, used when ``language_model`` is
            not given. Defaults to OLMo-7B-0724-Instruct, one of the paper's
            models.
        language_model: Optional already loaded causal language model.
        tokenizer: Optional already loaded tokenizer. It is changed in
            place: ``padding_side`` becomes ``"left"`` for batched
            generation, and ``pad_token`` becomes ``eos_token`` when unset,
            so code that shares this tokenizer sees the same settings.
        max_new_tokens: Maximum generated tokens per prompt. Greedy decoding
            makes the first answer independent of this limit once it fits;
            the paper used 512.
        judge: Optional ``judge(term, prompt, answer, reference) -> bool``
            called only for answers that fail string matching.
        model_kwargs: Extra arguments for ``from_pretrained``, such as
            ``{"torch_dtype": torch.float16}``.

    Examples:
        >>> from pyhealth.models import JargonExpansionLLM
        >>> model = JargonExpansionLLM(
        ...     model_name="allenai/OLMo-7B-0724-Instruct-hf"
        ... )  # doctest: +SKIP
        >>> output = model(
        ...     term=["PRN"],
        ...     prompt=["In a clinical note, PRN stands for"],
        ...     accepted_expansions=[["as needed"]],
        ... )  # doctest: +SKIP
        >>> output["answer"]  # doctest: +SKIP
        ['as needed']
    """

    def __init__(
        self,
        dataset: SampleDataset | None = None,
        model_name: str = "allenai/OLMo-7B-0724-Instruct-hf",
        language_model: torch.nn.Module | None = None,
        tokenizer: Any | None = None,
        max_new_tokens: int = 64,
        judge: JudgeFunction | None = None,
        model_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(dataset=dataset)
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be at least 1, got {max_new_tokens}")
        if (language_model is None) != (tokenizer is None):
            raise ValueError("Pass both language_model and tokenizer, or neither")
        if language_model is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_name)
            language_model = AutoModelForCausalLM.from_pretrained(
                model_name, **(model_kwargs or {})
            )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        self.model_name = model_name
        self.tokenizer = tokenizer
        self.language_model = language_model
        self.language_model.eval()
        self.max_new_tokens = max_new_tokens
        self.judge = judge

    @property
    def generation_device(self) -> torch.device:
        """The device that generation inputs must be on.

        A model loaded with ``device_map="auto"`` places its weights itself,
        so this follows the language model rather than :attr:`device`.

        Returns:
            The language model's device.

        Examples:
            >>> model.generation_device  # doctest: +SKIP
            device(type='cuda', index=0)
        """
        return getattr(self.language_model, "device", self.device)

    @torch.no_grad()
    def generate(self, prompts: Sequence[str]) -> tuple[list[str], torch.Tensor]:
        """Generates a greedy completion and a confidence for each prompt.

        Args:
            prompts: Prompt texts.

        Returns:
            The completions (prompt removed) and a tensor of shape
            ``(batch_size,)`` with the geometric mean probability of the
            tokens that make up each first answer.

        Examples:
            >>> texts, confidence = model.generate(
            ...     ["In a clinical note, PRN stands for"]
            ... )  # doctest: +SKIP
        """
        inputs = self.tokenizer(list(prompts), return_tensors="pt", padding=True)
        inputs = inputs.to(self.generation_device)
        outputs = self.language_model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        prompt_length = inputs["input_ids"].shape[1]
        new_tokens = outputs.sequences[:, prompt_length:]
        token_log_probs = self.language_model.compute_transition_scores(
            outputs.sequences, outputs.scores, normalize_logits=True
        )
        completions = []
        confidences = []
        for tokens, log_probs in zip(new_tokens, token_log_probs, strict=True):
            completion = self.tokenizer.decode(tokens, skip_special_tokens=True)
            answer_log_probs = log_probs[: self.count_answer_tokens(tokens, completion)]
            completions.append(completion)
            confidences.append(answer_log_probs.float().mean().exp().item())
        return completions, torch.tensor(confidences)

    def count_answer_tokens(self, tokens: torch.Tensor, completion: str) -> int:
        """Counts the generated tokens needed to spell out the first answer.

        Args:
            tokens: Generated token ids of one completion.
            completion: The decoded completion.

        Returns:
            The number of leading tokens that cover :func:`first_mention` of
            the completion, at least 1.

        Examples:
            >>> model.count_answer_tokens(tokens, " as needed. ")
            ... # doctest: +SKIP
            3
        """
        answer = first_mention(completion)
        if not answer:
            return 1
        for token_count in range(1, len(tokens) + 1):
            prefix = self.tokenizer.decode(
                tokens[:token_count], skip_special_tokens=True
            )
            if answer in prefix:
                return token_count
        return len(tokens)

    def score_answer(
        self, term: str, prompt: str, answer: str, accepted_expansions: Sequence[str]
    ) -> tuple[bool, bool]:
        """Scores one answer by string matching, then by the judge if set.

        Args:
            term: The jargon term.
            prompt: The prompt the model saw.
            answer: The first answer from :func:`first_mention`.
            accepted_expansions: Expansions that count as correct; the first
                is the reference passed to the judge.

        Returns:
            Whether the answer is correct, and whether the judge decided it.

        Examples:
            >>> model.score_answer(
            ...     "PRN", "PRN stands for", "as needed", ["as needed"]
            ... )  # doctest: +SKIP
            (True, False)
        """
        if expansion_matches(answer, accepted_expansions):
            return True, False
        if self.judge is None or not answer:
            return False, False
        verdict = self.judge(term, prompt, answer, accepted_expansions[0])
        return bool(verdict), True

    def score(
        self,
        terms: Sequence[str],
        prompts: Sequence[str],
        answers: Sequence[str],
        accepted_expansions: Sequence[Sequence[str]],
    ) -> tuple[list[bool], list[bool]]:
        """Scores answers by string matching, then by the judge if set.

        Args:
            terms: The jargon terms.
            prompts: The prompts the model saw.
            answers: First answers from :func:`first_mention`.
            accepted_expansions: Accepted expansions per item; the first is
                the reference passed to the judge.

        Returns:
            Whether each answer is correct, and whether the judge decided it.

        Examples:
            >>> correct, judged = model.score(
            ...     ["PRN"], ["PRN stands for"], ["as needed"], [["as needed"]]
            ... )  # doctest: +SKIP
            >>> correct  # doctest: +SKIP
            [True]
        """
        results = [
            self.score_answer(term, prompt, answer, expansions)
            for term, prompt, answer, expansions in zip(
                terms, prompts, answers, accepted_expansions, strict=True
            )
        ]
        correct = [is_correct for is_correct, _ in results]
        judged = [was_judged for _, was_judged in results]
        return correct, judged

    def forward(
        self,
        term: Sequence[str],
        prompt: Sequence[str],
        accepted_expansions: Sequence[Sequence[str]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Generates and, when labels are given, scores a batch of prompts.

        Args:
            term: The jargon terms of the batch.
            prompt: The task prompts of the batch.
            accepted_expansions: Optional accepted expansions per item. When
                given, the output includes ``correct``, ``y_true`` and
                ``judged``.
            **kwargs: Other batch fields, such as ``expansion`` or
                ``patient_id``; ignored.

        Returns:
            A dictionary with ``prompt``, ``generated`` (completions),
            ``answer`` (first answers), ``y_prob`` (confidence tensor) and,
            with labels, ``correct`` and ``y_true`` (float tensors) and
            ``judged`` (list of bools).

        Examples:
            >>> output = model(
            ...     term=["PRN"],
            ...     prompt=["In a clinical note, PRN stands for"],
            ...     accepted_expansions=[["as needed"]],
            ... )  # doctest: +SKIP
            >>> sorted(output)  # doctest: +SKIP
            ['answer', 'correct', 'generated', 'judged', 'prompt', ...]
        """
        prompts = list(prompt)
        completions, confidence = self.generate(prompts)
        answers = [first_mention(completion) for completion in completions]
        output: dict[str, Any] = {
            "prompt": prompts,
            "generated": completions,
            "answer": answers,
            "y_prob": confidence,
        }
        if accepted_expansions is None:
            return output
        correct, judged = self.score(term, prompts, answers, accepted_expansions)
        correctness = torch.tensor(correct, dtype=torch.float32)
        output["correct"] = correctness
        output["y_true"] = correctness
        output["judged"] = judged
        return output


def jargon_expansion_metrics(
    correct: Sequence[float],
    confidence: Sequence[float],
    bins: int = 10,
    coverages: Sequence[float] = (0.5, 0.8),
) -> dict[str, float]:
    """Accuracy, calibration and selective accuracy of jargon answers.

    Args:
        correct: 1 for a correct answer, 0 otherwise.
        confidence: The model's confidence for each answer, in ``[0, 1]``.
        bins: Number of equal-width bins for the expected calibration error.
        coverages: Fractions of most-confident answers kept when computing
            selective accuracy.

    Returns:
        A dictionary with ``accuracy``, ``ece`` and one
        ``selective_accuracy@<coverage>`` entry per coverage.

    Raises:
        ValueError: The inputs are empty or differ in length.

    Examples:
        >>> from pyhealth.models.jargon_expansion_llm import (
        ...     jargon_expansion_metrics,
        ... )
        >>> metrics = jargon_expansion_metrics(
        ...     [1, 1, 0, 0], [0.9, 0.8, 0.3, 0.6], coverages=(0.5,)
        ... )
        >>> metrics["accuracy"], metrics["selective_accuracy@0.5"]
        (0.5, 1.0)
    """
    correct_array = np.asarray(correct, dtype=float)
    confidence_array = np.asarray(confidence, dtype=float)
    if correct_array.size == 0 or correct_array.shape != confidence_array.shape:
        raise ValueError("correct and confidence must be non-empty and equal length")
    metrics = {
        "accuracy": float(correct_array.mean()),
        "ece": float(ece_confidence_binary(confidence_array, correct_array, bins=bins)),
    }
    most_confident_first = np.argsort(-confidence_array, kind="stable")
    for coverage in coverages:
        kept = max(1, round(coverage * correct_array.size))
        kept_correct = correct_array[most_confident_first[:kept]]
        metrics[f"selective_accuracy@{coverage}"] = float(kept_correct.mean())
    return metrics
