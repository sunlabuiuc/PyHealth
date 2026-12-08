# Contributor: Angel Martinez Romero (angel12@illinois.edu)
# Paper: Diagnosing our datasets: How does my language model learn clinical
#   information? (Jia, Sontag and Agrawal, CHIL 2025)
# Paper link: https://arxiv.org/abs/2505.15024
# Description: Open-ended expansion of clinical jargon from MedLingo, with
#   options for the number of demonstrations and for the clinical context.

"""Clinical jargon expansion task for MedLingo."""

from typing import Any, ClassVar

from ..data import Patient
from .base_task import BaseTask

DEMONSTRATION_WITH_CONTEXT = (
    "In a clinical note that mentions a high creat, creat stands for creatine."
)
DEMONSTRATION_WITHOUT_CONTEXT = "In a clinical note, creat stands for creatine."
CONTEXT_FREE_TEMPLATE = "In a clinical note, {term} stands for"
SUPPORTED_SHOTS = (0, 1)


def clean_text(value: Any) -> str:
    """Returns a stripped string, or ``""`` for missing values.

    Args:
        value: An event attribute, possibly ``None`` or a float ``NaN``.

    Returns:
        The stripped text, or an empty string.

    Examples:
        >>> from pyhealth.tasks.clinical_jargon_expansion import clean_text
        >>> clean_text("  PRN ")
        'PRN'
        >>> clean_text(None)
        ''
    """
    if isinstance(value, str):
        return value.strip()
    return ""


def strip_demonstration(question: str) -> str:
    """Removes the paper's one-shot demonstration from a MedLingo question.

    Every MedLingo question starts with the same worked example (``creat``
    stands for ``creatine``). Removing it gives the zero-shot version of the
    same question.

    Args:
        question: A MedLingo ``question`` field.

    Returns:
        The question without the leading demonstration. Questions that do
        not start with it are returned stripped but otherwise unchanged.

    Examples:
        >>> from pyhealth.tasks.clinical_jargon_expansion import (
        ...     strip_demonstration,
        ... )
        >>> strip_demonstration(
        ...     "In a clinical note that mentions a high creat, creat stands "
        ...     "for creatine. In a note that mentions HTN, HTN stands for"
        ... )
        'In a note that mentions HTN, HTN stands for'
    """
    question = question.strip()
    if question.startswith(DEMONSTRATION_WITH_CONTEXT):
        return question[len(DEMONSTRATION_WITH_CONTEXT) :].strip()
    return question


def build_jargon_prompt(term: str, question: str, shots: int, context: bool) -> str:
    """Builds the cloze prompt for one term.

    Args:
        term: The jargon term, e.g. ``"PRN"``.
        question: The MedLingo question for the term, with or without the
            demonstration.
        shots: ``0`` for no demonstration, ``1`` for the paper's
            ``creat`` demonstration.
        context: ``True`` keeps MedLingo's minimal clinical sentence;
            ``False`` asks about the term alone.

    Returns:
        The prompt text, ending where the model should write the expansion.

    Raises:
        ValueError: ``shots`` is not 0 or 1.

    Examples:
        >>> from pyhealth.tasks.clinical_jargon_expansion import (
        ...     build_jargon_prompt,
        ... )
        >>> build_jargon_prompt("HTN", "", shots=0, context=False)
        'In a clinical note, HTN stands for'
        >>> prompt = build_jargon_prompt("HTN", "", shots=1, context=False)
        >>> prompt.startswith("In a clinical note, creat stands for creatine.")
        True
    """
    if shots not in SUPPORTED_SHOTS:
        raise ValueError(f"shots must be 0 or 1, got {shots}")
    if context:
        demonstration = DEMONSTRATION_WITH_CONTEXT
        target = strip_demonstration(question)
    else:
        demonstration = DEMONSTRATION_WITHOUT_CONTEXT
        target = CONTEXT_FREE_TEMPLATE.format(term=term.strip())
    if shots == 0:
        return target
    return f"{demonstration} {target}"


def accepted_expansions_for(answer: str, word2_expansion: str) -> list[str]:
    """Lists every expansion that counts as a correct answer.

    MedLingo's ``answer`` sometimes joins alternatives with *or*, as in
    ``"tracheotomy or tracheostomy"``. Each alternative is accepted on its
    own, and so is the ``word2`` expansion. The full ``answer`` stays first.

    The split assumes *or* joins alternative expansions of the same term,
    which holds for all seven MedLingo answers that contain it. An answer
    whose *or* is part of the meaning, such as ``"left or right"``, would
    wrongly accept each side alone. Because matching looks for an accepted
    expansion anywhere in the answer, a one-word alternative also accepts
    any answer that contains that word. Three MedLingo answers have one-word
    alternatives: ``"tracheotomy or tracheostomy"``, ``"osmolarity or
    osmolality"`` and ``"drip or drop"``. The first four words are specific
    terms, but *drip* and *drop* are common words, so an answer such as
    ``"blood pressure drop"`` would be accepted for gtt.

    Args:
        answer: MedLingo's ``answer`` field.
        word2_expansion: MedLingo's ``word2`` field, possibly empty.

    Returns:
        The accepted expansions without case-insensitive duplicates.

    Examples:
        >>> from pyhealth.tasks.clinical_jargon_expansion import (
        ...     accepted_expansions_for,
        ... )
        >>> accepted_expansions_for("drip or drop", "guttae")
        ['drip or drop', 'drip', 'drop', 'guttae']
        >>> accepted_expansions_for("as needed", "as needed")
        ['as needed']
    """
    candidates = [answer, *answer.split(" or "), word2_expansion]
    accepted: list[str] = []
    for candidate in candidates:
        candidate = candidate.strip()
        if candidate and candidate.lower() not in (item.lower() for item in accepted):
            accepted.append(candidate)
    return accepted


class ClinicalJargonExpansion(BaseTask):
    """Expand a clinical abbreviation or shorthand term into its meaning.

    Works with :class:`~pyhealth.datasets.MedLingoDataset`. Each MedLingo
    item becomes one sample whose ``prompt`` is a cloze sentence ending in
    ``"<term> stands for"``. A language model completes it, and the
    completion is compared with the reference expansion, as in `Jia, Sontag
    and Agrawal (2025) <https://arxiv.org/abs/2505.15024>`_.

    The defaults (``shots=1``, ``context=True``) reproduce the paper's
    MedLingo prompts exactly. The other settings support two ablations not
    in the paper: zero-shot prompting (``shots=0``) and asking about the term
    without its clinical sentence (``context=False``).

    Each sample has:

    - ``term`` (raw): the jargon term, e.g. ``"PRN"``.
    - ``prompt`` (text): the prompt for the model.
    - ``expansion`` (raw): the reference answer (MedLingo's ``answer``).
    - ``accepted_expansions`` (raw): every expansion counted as correct,
      from :func:`accepted_expansions_for`.

    Args:
        shots: Number of demonstrations, 0 or 1. Defaults to 1.
        context: Whether to keep MedLingo's minimal clinical sentence.
            Defaults to ``True``.

    Raises:
        ValueError: ``shots`` is not 0 or 1.

    Examples:
        >>> from pyhealth.datasets import MedLingoDataset
        >>> from pyhealth.tasks import ClinicalJargonExpansion
        >>> dataset = MedLingoDataset(root="/data/medlingo")  # doctest: +SKIP
        >>> task = ClinicalJargonExpansion(shots=0, context=False)
        >>> task.task_name
        'ClinicalJargonExpansion_shots0_nocontext'
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
    """

    task_name: str = "ClinicalJargonExpansion"
    input_schema: ClassVar[dict[str, str]] = {"term": "raw", "prompt": "text"}
    output_schema: ClassVar[dict[str, str]] = {
        "expansion": "raw",
        "accepted_expansions": "raw",
    }

    def __init__(self, shots: int = 1, context: bool = True) -> None:
        if shots not in SUPPORTED_SHOTS:
            raise ValueError(f"shots must be 0 or 1, got {shots}")
        super().__init__()
        self.shots = shots
        self.context = context
        context_label = "context" if context else "nocontext"
        self.task_name = f"ClinicalJargonExpansion_shots{shots}_{context_label}"

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        """Turns one MedLingo item into a prompt sample.

        Args:
            patient: A record from :class:`~pyhealth.datasets.MedLingoDataset`
                holding one ``questions`` event.

        Returns:
            A list with one sample, or an empty list when the record has no
            usable term, question or answer.

        Examples:
            >>> from pyhealth.tasks import ClinicalJargonExpansion
            >>> task = ClinicalJargonExpansion()
            >>> samples = task(patient)  # doctest: +SKIP
            >>> samples[0]["prompt"].endswith("PRN stands for")  # doctest: +SKIP
            True
        """
        samples = []
        for event in patient.get_events(event_type="questions"):
            term = clean_text(event.word1)
            question = clean_text(event.question)
            answer = clean_text(event.answer)
            if not term or not question or not answer:
                continue
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "term": term,
                    "prompt": build_jargon_prompt(
                        term, question, self.shots, self.context
                    ),
                    "expansion": answer,
                    "accepted_expansions": accepted_expansions_for(
                        answer, clean_text(event.word2)
                    ),
                }
            )
        return samples
