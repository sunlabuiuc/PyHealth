# Zhaojie Chai (ZhaojieC)
"""Aggregate code coverage for frozen structured EHR tokenizers."""

from collections import Counter
from collections.abc import Iterable
from numbers import Integral
from typing import Any, Protocol


class EventTokenizer(Protocol):
    """Structured mapping interface shared by CLMBR and HFEHR tokenizers.

    Examples:
        >>> class ToyTokenizer:
        ...     def __len__(self):
        ...         return 1
        ...     def event_to_id(self, code, value=None):
        ...         return 0 if code == "dx/1" else None
        >>> tokenizer: EventTokenizer = ToyTokenizer()
        >>> tokenizer.event_to_id("dx/1")
        0
    """

    def event_to_id(self, code: str, value: Any = None) -> int | None: ...

    def __len__(self) -> int: ...


def vocabulary_coverage(
    events: Iterable[tuple[str, Any]],
    tokenizer: EventTokenizer,
    *,
    special_ids: Iterable[int] = (),
) -> dict:
    """Describe one fixed task view before deduplication or context truncation.

    Pass each observed (namespaced code, value) exactly once per occurrence.
    Use the task's prediction cutoff and the model's value representation.
    A distinct code counts as covered if at least one observed value maps.
    The partial count flags codes for which some values fail. The event rate
    gives repeated observations their actual weight. Both rates are undefined
    on empty input. Supply any reserved token IDs the lookup can return.

    Use only with fixed event-level lookups. Subword pieces alone cannot
    establish that a clinical code maps. Coverage does not check units.
    The returned counts contain no raw codes, values or sample identifiers.

    Examples:
        >>> class Lookup:
        ...     def __len__(self):
        ...         return 1
        ...     def event_to_id(self, code, value=None):
        ...         return {"dx/1": 0}.get(code)
        >>> events = [("dx/1", None), ("dx/1", None), ("dx/2", None)]
        >>> result = vocabulary_coverage(events, Lookup())
        >>> result["distinct_coverage"], result["mapped_events"]
        (0.5, 2)
    """
    if not callable(getattr(tokenizer, "event_to_id", None)):
        raise TypeError("Expected a structured event tokenizer")
    size = len(tokenizer)
    special = set()
    for i in special_ids:
        if isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < size:
            raise ValueError("Invalid special token ID")
        special.add(i)
    total, hits = Counter(), Counter()
    for code, value in events:
        if not isinstance(code, str) or not code or code != code.strip():
            raise ValueError("Expected a nonempty canonical code string")
        total[code] += 1
        index = tokenizer.event_to_id(code, value)
        if index is None:
            continue
        if (
            isinstance(index, bool)
            or not isinstance(index, Integral)
            or not 0 <= index < size
        ):
            raise ValueError("Invalid mapped token ID")
        if index not in special:
            hits[code] += 1
    n = total.total()
    return {
        "distinct_codes": len(total),
        "mapped_distinct_codes": len(hits),
        "partially_mapped_codes": sum(hits[c] < total[c] for c in hits),
        "distinct_coverage": len(hits) / len(total) if total else None,
        "events": n,
        "mapped_events": hits.total(),
        "event_coverage": hits.total() / n if n else None,
    }


def task_vocabulary_coverage(
    samples: Iterable[dict],
    tokenizer: EventTokenizer,
    *,
    cutoff_key: str,
    special_ids: Iterable[int],
) -> dict:
    """Measure a fixed, partitioned FM events view, before model truncation.

    Pass each prediction window once, with its audit cutoff attached. Keep
    the dataset, view, seed and partition in the enclosing result metadata.
    Supply all reserved IDs for the exact tokenizer, including unknown IDs.
    No ordering between windows is assumed. Preserve order within windows.

    Examples:
        >>> class Lookup:
        ...     def __len__(self):
        ...         return 2
        ...     def event_to_id(self, code, value=None):
        ...         return 1 if code == "dx/1" else 0
        >>> row = {"cut": 3, "events": [(1, "dx/1", None, None),
        ...                              (3, "dx/2", None, None)]}
        >>> result = task_vocabulary_coverage(
        ...     [row], Lookup(), cutoff_key="cut", special_ids=[0])
        >>> result["distinct_coverage"]
        0.5
    """

    def observations():
        for sample in samples:
            cutoff = sample[cutoff_key]
            if cutoff is None:
                raise ValueError("Missing prediction cutoff")
            previous = None
            for stamp, code, value, _unit in sample["events"]:
                if stamp is None or stamp > cutoff:
                    raise ValueError("Event outside the prediction window")
                if previous is not None and stamp < previous:
                    raise ValueError("Unsorted event timeline")
                previous = stamp
                yield code, value

    return vocabulary_coverage(observations(), tokenizer, special_ids=special_ids)
