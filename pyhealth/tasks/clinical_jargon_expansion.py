# Contributor: Jiayin Liu (NetID: jiayin6)
# Paper: Diagnosing our datasets: How does my language model learn clinical
#   information? (Jia, Sontag and Agrawal, CHIL 2025)
# Paper link: https://arxiv.org/abs/2505.15024
# Description: Clinical jargon expansion on MedLingo. Each record becomes a
#   cloze prompt ending in "<term> stands for"; options control the number of
#   demonstrations (E1) and how much clinical context the prompt keeps (E2).

"""Clinical jargon expansion task for MedLingo."""

import re
from dataclasses import dataclass
from typing import Any, ClassVar

from ..data import Patient
from .base_task import BaseTask

#: The one-shot demonstration that opens every MedLingo question.
MEDLINGO_DEMONSTRATION = (
    "In a clinical note that mentions a high creat, creat stands for creatine."
)
DEMONSTRATION_TERM = "creat"
DEMONSTRATION_EXPANSION = "creatine"

CONTEXT_MODES = ("sentence", "domain", "none")

_TARGET_PATTERN = re.compile(
    r"^(?P<lead>.+), (?P<term>\S+) (?P<verb>stands for|means)\s*$"
)


@dataclass(frozen=True)
class MedLingoQuestion:
    """The parts of a MedLingo question, after the demonstration.

    MedLingo's target sentences vary ("In a clinical note that mentions
    ...", "In the physical exam note that mentions ...", "In a prescription
    that states ..."), so the clinical lead-in is kept verbatim.

    Attributes:
        lead: The clinical lead-in, e.g. ``"In a clinical note that mentions
            a patient has HTN"``.
        term: The jargon term the question asks about.
        verb: The cloze verb, ``"stands for"`` or ``"means"``.

    Examples:
        >>> question = parse_medlingo_question(
        ...     "In a clinical note that mentions a high creat, creat stands "
        ...     "for creatine. In a clinical note that mentions a patient has "
        ...     "HTN, HTN stands for"
        ... )
        >>> question.term, question.lead
        ('HTN', 'In a clinical note that mentions a patient has HTN')
    """

    lead: str
    term: str
    verb: str

    def sentence(self) -> str:
        """Returns the target sentence with its clinical context.

        Returns:
            The question without the demonstration.

        Examples:
            >>> MedLingoQuestion(
            ...     "In a clinical note that mentions a patient has HTN",
            ...     "HTN",
            ...     "stands for",
            ... ).sentence()
            'In a clinical note that mentions a patient has HTN, HTN stands for'
        """
        return f"{self.lead}, {self.term} {self.verb}"


def parse_medlingo_question(question: str) -> MedLingoQuestion | None:
    """Splits a MedLingo question into lead-in, term and verb.

    The leading demonstration, if present, is removed first.

    Args:
        question: A question from MedLingo's ``question`` column.

    Returns:
        The parsed question, or ``None`` if it does not end in
        ``", <term> stands for"`` or ``", <term> means"``.

    Examples:
        >>> parse_medlingo_question("What is HTN?") is None
        True
        >>> parse_medlingo_question(
        ...     "In a clinical note that mentions ECG shows brady, brady means"
        ... ).verb
        'means'
    """
    text = " ".join(question.split())
    if text.startswith(MEDLINGO_DEMONSTRATION):
        text = text[len(MEDLINGO_DEMONSTRATION) :].strip()
    match = _TARGET_PATTERN.match(text)
    if match is None:
        return None
    return MedLingoQuestion(**match.groupdict())


def build_jargon_prompt(
    term: str,
    question: str,
    shots: int = 1,
    context: str = "sentence",
) -> str:
    """Builds the cloze prompt for one MedLingo item.

    ``context`` sets how much of MedLingo's clinical sentence is kept:

    * ``"sentence"``: the original question, e.g. ``"In a clinical note that
      mentions a patient has HTN, HTN stands for"`` (the paper's setup).
    * ``"domain"``: only the clinical framing, ``"In a clinical note, HTN
      stands for"``.
    * ``"none"``: the term alone, ``"HTN stands for"``.

    With ``shots=1`` the paper's ``creat`` demonstration is prepended,
    rewritten in the same context mode so the format of the example matches
    the format of the target.

    Args:
        term: The jargon term (MedLingo's ``word1``).
        question: MedLingo's ``question``.
        shots: Number of demonstrations, 0 or 1.
        context: One of ``"sentence"``, ``"domain"`` or ``"none"``.

    Returns:
        The prompt, ending where the model should write the expansion.

    Raises:
        ValueError: ``shots`` or ``context`` is not supported, or
            ``context="sentence"`` and the question does not follow
            MedLingo's template.

    Examples:
        >>> question = (
        ...     "In a clinical note that mentions a high creat, creat stands "
        ...     "for creatine. In a medical record that mentions a patient has "
        ...     "HTN, HTN stands for"
        ... )
        >>> build_jargon_prompt("HTN", question, shots=0, context="none")
        'HTN stands for'
        >>> build_jargon_prompt("HTN", question, shots=0, context="domain")
        'In a clinical note, HTN stands for'
    """
    if shots not in (0, 1):
        raise ValueError(f"shots must be 0 or 1, got {shots}")
    if context not in CONTEXT_MODES:
        raise ValueError(f"context must be one of {CONTEXT_MODES}, got {context!r}")
    if context == "sentence":
        parsed = parse_medlingo_question(question)
        if parsed is None:
            raise ValueError(
                f"Question for {term!r} does not follow the MedLingo template: "
                f"{question!r}"
            )
        target = parsed.sentence()
        demonstration = MEDLINGO_DEMONSTRATION
    elif context == "domain":
        target = f"In a clinical note, {term} stands for"
        demonstration = (
            f"In a clinical note, {DEMONSTRATION_TERM} stands for "
            f"{DEMONSTRATION_EXPANSION}."
        )
    else:
        target = f"{term} stands for"
        demonstration = f"{DEMONSTRATION_TERM} stands for {DEMONSTRATION_EXPANSION}."
    return f"{demonstration} {target}" if shots == 1 else target


class ClinicalJargonExpansion(BaseTask):
    """Expand a clinical jargon term (MedLingo, Jia et al. 2025).

    Works with :class:`~pyhealth.datasets.MedLingoDataset`. Each MedLingo
    record becomes one sample whose ``prompt`` a language model completes
    with the term's expansion. The reference ``answer`` may list
    alternatives joined by ``" or "`` (e.g. ``"osmolarity or osmolality"``).

    The two options are the E1 and E2 ablations of the reproduction:

    * ``shots`` (E1): 1 keeps the paper's one-shot ``creat`` demonstration,
      0 drops it.
    * ``context`` (E2): ``"sentence"`` keeps MedLingo's minimal clinical
      sentence (the paper's setup), ``"domain"`` keeps only "In a clinical
      note", and ``"none"`` gives the bare term. See
      :func:`build_jargon_prompt`.

    Args:
        shots: Number of demonstrations, 0 or 1. Defaults to 1.
        context: ``"sentence"``, ``"domain"`` or ``"none"``. Defaults to
            ``"sentence"``.

    Attributes:
        task_name: Includes the options, so each configuration gets its own
            sample cache.
        input_schema: ``item_id``, ``term``, ``prompt`` and ``question``, all
            raw strings or ints.
        output_schema: ``answer`` (raw string) and ``expansion`` (MedLingo's
            ``word2``, raw string).

    Examples:
        >>> from pyhealth.datasets import MedLingoDataset
        >>> from pyhealth.tasks import ClinicalJargonExpansion
        >>> task = ClinicalJargonExpansion(shots=0, context="none")
        >>> task.task_name
        'ClinicalJargonExpansion_shots0_none'
        >>> dataset = MedLingoDataset(root="/data/medlingo")  # doctest: +SKIP
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
        >>> samples[0]["prompt"]  # doctest: +SKIP
        'PRN stands for'
    """

    input_schema: ClassVar[dict[str, str]] = {
        "item_id": "raw",
        "term": "raw",
        "prompt": "raw",
        "question": "raw",
    }
    output_schema: ClassVar[dict[str, str]] = {"answer": "raw", "expansion": "raw"}

    def __init__(self, shots: int = 1, context: str = "sentence") -> None:
        if shots not in (0, 1):
            raise ValueError(f"shots must be 0 or 1, got {shots}")
        if context not in CONTEXT_MODES:
            raise ValueError(f"context must be one of {CONTEXT_MODES}, got {context!r}")
        self.shots = shots
        self.context = context
        self.task_name = f"ClinicalJargonExpansion_shots{shots}_{context}"
        super().__init__()

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        """Turns one MedLingo record into a prompt sample.

        Args:
            patient: A :class:`~pyhealth.data.Patient` holding one
                ``medlingo`` event; MedLingo has one record per row.

        Returns:
            A list with one sample, or an empty list if the record has no
            ``medlingo`` event.

        Examples:
            >>> task = ClinicalJargonExpansion()
            >>> samples = task(patient)  # doctest: +SKIP
            >>> samples[0]["prompt"].endswith("stands for")  # doctest: +SKIP
            True
        """
        samples = []
        for event in patient.get_events(event_type="medlingo"):
            term = str(event.word1).strip()
            question = str(event.question).strip()
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "item_id": int(patient.patient_id) + 1,
                    "term": term,
                    "question": question,
                    "prompt": build_jargon_prompt(
                        term, question, shots=self.shots, context=self.context
                    ),
                    "answer": str(event.answer).strip(),
                    "expansion": str(event.word2).strip(),
                }
            )
        return samples
