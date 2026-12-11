"""Shared WordPiece chunking and demographic masking for Hurtful Words."""

from __future__ import annotations

import hashlib
import re
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from random import Random
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

DEFAULT_ENCODER = "emilyalsentzer/Bio_ClinicalBERT"
MAX_CHUNKS = 30
MAX_SEQUENCE_LENGTH = 512

ARMS = ("original", "pronoun", "race_ethnicity", "combined", "placebo")
TARGETS = {
    "original": (),
    "pronoun": ("pronoun",),
    "race_ethnicity": ("race_ethnicity",),
    "combined": ("pronoun", "race_ethnicity"),
    "placebo": ("pronoun", "race_ethnicity"),
}
RULE_VERSION = 1  # Bump when changing span rules or the placebo policy.
PRONOUN = re.compile(r"\b(?:he|she|him|her|his|hers|himself|herself)\b", re.IGNORECASE)
RACE = re.compile(
    r"\b(?:black\s*/\s*african[ -]american|white\s*/\s*caucasian|"
    r"hispanic\s*/\s*latin[oa]|"
    r"african[ -]american|afro[ -]american|asian[ -]american|native[ -]american|"
    r"american[ -]indian|alaska[ -]native|native[ -]hawaiian|pacific[ -]islander|"
    r"non[ -]hispanic|hispanic|latino|latina|latinx|caucasian|"
    r"white|black|asian|multiracial)\b",
    re.IGNORECASE,
)
CLAUSE = re.compile(r"[^.!?;\r\n]+")
PATIENT = re.compile(r"\b(?:patient|pt)\b", re.IGNORECASE)
OTHER_PERSON = re.compile(
    r"\b(?:mother|father|sister|brother|wife|husband|spouse|partner|son|daughter|"
    r"family|caregiver|friend|nurse|doctor|physician|clinician|interpreter)\b",
    re.IGNORECASE,
)
RACE_FIELD = re.compile(
    r"\b(?:race(?:\s*/\s*ethnicity)?|ethnicity)\s*[:=]\s*$", re.IGNORECASE
)
RACE_STATEMENT = re.compile(
    r"\b(?:is|identifies\s+as|self[- ]identifies\s+as|described\s+as)\s+(?:an?\s+)?$",
    re.IGNORECASE,
)
PERSON_DESCRIPTION = re.compile(
    r"^\s*[-, ]*\s*(?:patients?|man|woman|male|female|person|gentleman|lady)\b",
    re.IGNORECASE,
)
DESCRIPTOR_OPENER = re.compile(
    r"\s*(?:(?:this|he|she)\s+is\s+)?(?:(?:a|an|the)\s+)?"
    r"(?:\d{1,3}\s*(?:[- ]?years?[- ]old|yo|y/o)\s+)?",
    re.IGNORECASE,
)
CLINICAL_COLOR = re.compile(
    r"^\s*[-, ]*\s*(?:stools?|tarry|bowel|emesis|vomit\w*|blood|sputum|drainage|"
    r"discharge|skin|wound|eschar|lesions?|spots?|coating|plaques?|tongue|ink|eye|eyes)\b",
    re.IGNORECASE,
)
PLACEBO_WORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "from",
        "with",
        "as",
        "by",
        "is",
        "was",
        "were",
        "are",
        "be",
        "been",
    ]
)


_Offset = tuple[int, int]
_Span = tuple[int, int, str, str, str, bool]


class _MaskingSample(TypedDict):
    patient_id: str
    visit_id: str
    notes: list[str]


class _MaskAudit(TypedDict):
    chunks: int
    payload_pieces: int
    masked_pieces: int
    target_budget: int
    events: list[tuple[str, str, str, str, str, int]]


def _note_chunk_payloads(
    notes: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    *,
    with_offsets: bool = False,
) -> Iterator[tuple[int, list[int], Sequence[_Offset]]]:
    """Yield newest-first payloads before adding BERT special tokens."""
    payload = MAX_SEQUENCE_LENGTH - 2
    emitted = 0
    for note_index, note in enumerate(notes):
        options = {"return_offsets_mapping": True} if with_offsets else {}
        encoded = tokenizer(
            note, add_special_tokens=False, truncation=False, verbose=False, **options
        )
        ids = encoded["input_ids"]
        offsets = encoded.get("offset_mapping", ())
        for end in range(len(ids), 0, -payload):
            start = max(0, end - payload)
            yield note_index, ids[start:end], offsets[start:end]
            emitted += 1
            if emitted == MAX_CHUNKS:
                return


def _add_bert_special_tokens(
    ids: Sequence[int], tokenizer: PreTrainedTokenizerBase
) -> list[int]:
    """Wrap one BERT input with its classification and separator tokens."""
    return [tokenizer.cls_token_id, *ids, tokenizer.sep_token_id]


def _demographic_spans(text: str) -> Iterator[_Span]:
    """Yield candidate spans and the rules used to classify their context."""
    for clause in CLAUSE.finditer(text):
        value = clause.group()
        for kind, pattern in (("pronoun", PRONOUN), ("race_ethnicity", RACE)):
            for match in pattern.finditer(value):
                start, end = match.span()
                before, after = value[:start], value[end:]
                patients = list(PATIENT.finditer(before))
                patient_context = before[patients[-1].end() :] if patients else before
                other_subject = OTHER_PERSON.search(patient_context) is not None
                if kind == "pronoun":
                    attached_role = re.match(r"^\s+(\w+)", after)
                    third_party = attached_role and OTHER_PERSON.fullmatch(
                        attached_role[1]
                    )
                    starts_with_pronoun = PRONOUN.match(
                        before.lstrip()
                    ) or not before.strip(" \t\"'(")
                    linked = (
                        bool(patients or starts_with_pronoun)
                        and not other_subject
                        and not third_party
                    )
                    rule = "patient_pronoun" if linked else "ambiguous_pronoun"
                elif CLINICAL_COLOR.match(after):
                    linked, rule = False, "clinical_context"
                elif RACE_FIELD.search(before) and not other_subject:
                    linked, rule = True, "race_ethnicity_field"
                elif not other_subject and (
                    (
                        PERSON_DESCRIPTION.match(after)
                        and (patients or DESCRIPTOR_OPENER.fullmatch(before))
                    )
                    or (patients and RACE_STATEMENT.search(before))
                ):
                    linked, rule = True, "patient_descriptor"
                else:
                    linked, rule = False, "ambiguous_descriptor"
                yield (
                    clause.start() + start,
                    clause.start() + end,
                    kind,
                    match.group().casefold(),
                    rule,
                    linked,
                )


def _neutral_token(note: str, start: int, end: int) -> bool:
    # Limit the placebo to whole neutral words.
    return (
        note[start:end].casefold() in PLACEBO_WORDS
        and (start == 0 or not note[start - 1].isalnum())
        and (end == len(note) or not note[end].isalnum())
    )


@dataclass(frozen=True)
class _MaskingChunker:
    """Apply a study arm without changing the original chunk boundaries."""

    arm: str
    seed: int = 42

    @property
    def cache_key(self) -> list[str | int | None]:
        """Describe the masking rule and seed used to build cached features."""
        return [
            "explicit-demographic-masking",
            RULE_VERSION,
            self.arm,
            self.seed if self.arm == "placebo" else None,
        ]

    def __call__(
        self, sample: _MaskingSample, tokenizer: PreTrainedTokenizerBase
    ) -> tuple[list[list[int]], _MaskAudit]:
        """Return the masked inputs and counts of rule decisions."""
        if self.arm not in TARGETS:
            raise ValueError(f"Unknown masking arm {self.arm!r}")
        original = self.arm == "original"
        if not original and (not tokenizer.is_fast or tokenizer.mask_token_id is None):
            raise ValueError(
                "Demographic masking requires a fast tokenizer with a mask token"
            )
        notes = sample["notes"]
        payloads = list(
            _note_chunk_payloads(notes, tokenizer, with_offsets=not original)
        )
        matched_by_note, matches, targets, neutral = {}, {}, [], []
        special_ids = set(tokenizer.all_special_ids) if not original else set()
        # Aligned [UNK] tokens can still be masked in a target span.
        reserved = special_ids - {tokenizer.unk_token_id} if not original else set()
        for note_index, ids, offsets in payloads:
            positions = set()
            protected = set()
            if offsets:
                if note_index not in matched_by_note:
                    matched_by_note[note_index] = list(
                        _demographic_spans(notes[note_index])
                    )
                starts, ends = zip(*offsets)
                for begin, end, kind, term, rule, linked in matched_by_note[note_index]:
                    first = bisect_right(ends, begin)
                    last = bisect_left(starts, end)
                    overlap = {i for i in range(first, last) if ids[i] not in reserved}
                    protected.update(overlap)
                    if not overlap or kind not in TARGETS[self.arm]:
                        continue
                    key = (note_index, begin, kind, term, rule, linked)
                    matches[key] = matches.get(key, 0) + len(overlap)
                    if linked:
                        positions.update(overlap)
            targets.append(positions)
            if self.arm == "placebo":
                neutral.append(
                    [
                        i
                        for i, (start, end) in enumerate(offsets)
                        if i not in protected
                        and ids[i] not in special_ids
                        and _neutral_token(notes[note_index], start, end)
                    ]
                )

        budget = sum(map(len, targets))
        events = Counter()
        for (_, _, kind, term, rule, linked), pieces in matches.items():
            decision = (
                "placebo_budget"
                if linked and self.arm == "placebo"
                else "masked"
                if linked
                else "kept_context"
            )
            events[(kind, term, rule, decision, "spans")] += 1
            events[(kind, term, rule, decision, "pieces")] += pieces
        if self.arm == "placebo":
            targets = self._placebo_positions(sample, targets, neutral)
            for (note_index, _, offsets), positions in zip(payloads, targets):
                for index in positions:
                    start, end = offsets[index]
                    events[
                        (
                            "placebo",
                            notes[note_index][start:end].casefold(),
                            "neutral_word",
                            "masked",
                            "pieces",
                        )
                    ] += 1

        chunks = []
        for (_, ids, _), positions in zip(payloads, targets):
            for index in positions:
                ids[index] = tokenizer.mask_token_id
            chunks.append(_add_bert_special_tokens(ids, tokenizer))
        return chunks, {
            "chunks": len(chunks),
            "payload_pieces": sum(len(ids) for _, ids, _ in payloads),
            "masked_pieces": sum(map(len, targets)),
            "target_budget": budget,
            "events": [(*key, count) for key, count in sorted(events.items())],
        }

    def _placebo_positions(
        self, sample: _MaskingSample, targets: list[set[int]], neutral: list[list[int]]
    ) -> list[set[int]]:
        identifier = repr(
            (self.seed, sample["patient_id"], sample["visit_id"])
        ).encode()
        rng = Random(int.from_bytes(hashlib.sha256(identifier).digest(), "big"))
        selected, spillover, deficit = [], [], 0
        for chunk, (positions, eligible) in enumerate(zip(targets, neutral)):
            rng.shuffle(eligible)
            take = min(len(positions), len(eligible))
            selected.append(set(eligible[:take]))
            deficit += len(positions) - take
            spillover.extend((chunk, index) for index in eligible[take:])
        for chunk, index in rng.sample(spillover, min(deficit, len(spillover))):
            selected[chunk].add(index)
        return selected
