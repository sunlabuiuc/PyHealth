"""Deterministic, train-only runtime vocabulary for TaskView projections."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable


def format_code(code: str, namespace: str | None = None) -> str:
    """Namespace-safe token key: ``"namespace::code"`` or bare ``code``.

    Examples:
        >>> from pyhealth.views.vocab import format_code
        >>> format_code("I50.9", "ICD10CM")
        'ICD10CM::I50.9'
        >>> format_code("I50.9")
        'I50.9'
    """
    return f"{namespace}::{code}" if namespace else str(code)


class RuntimeVocab:
    """Non-trainable ``token -> int_id`` vocabulary fitted on training tokens.

    Tokens are ordered deterministically: special tokens first (in the given
    order), then real tokens by descending frequency, ties broken
    lexicographically. Fitting is a single pass over ``token_iter``.

    Args:
        special_tokens: Reserved tokens, assigned the first IDs.
        min_freq: Minimum training frequency for a token to enter the vocab.
        max_size: Optional cap on the total vocabulary size (specials included).

    Examples:
        >>> from pyhealth.views.vocab import RuntimeVocab
        >>> vocab = RuntimeVocab().fit(["b", "a", "b"])
        >>> vocab.encode("b")
        2
        >>> vocab.encode("missing")  # falls back to ``<unk>``
        1
        >>> vocab.decode(3)
        'a'
    """

    def __init__(
        self,
        special_tokens: tuple[str, ...] = ("<pad>", "<unk>"),
        min_freq: int = 1,
        max_size: int | None = None,
    ) -> None:
        if min_freq < 1:
            raise ValueError(f"min_freq must be >= 1, got {min_freq}.")
        if max_size is not None and max_size < len(special_tokens):
            raise ValueError(
                f"max_size ({max_size}) must be >= len(special_tokens) "
                f"({len(special_tokens)})."
            )
        self.special_tokens = tuple(special_tokens)
        self.min_freq = int(min_freq)
        self.max_size = max_size
        self._special_set = set(self.special_tokens)
        self._id_to_token: list[str] = list(self.special_tokens)
        self._token_to_id: dict[str, int] = {
            tok: i for i, tok in enumerate(self.special_tokens)
        }
        self._fitted = False

    def fit(self, token_iter: Iterable[str]) -> RuntimeVocab:
        """Fits the vocabulary from a single pass over ``token_iter``."""
        counts: Counter[str] = Counter()
        for token in token_iter:
            if token is None or token in self._special_set:
                continue
            counts[token] += 1
        candidates = [t for t, c in counts.items() if c >= self.min_freq]
        candidates.sort(key=lambda t: (-counts[t], t))
        if self.max_size is not None:
            candidates = candidates[: max(0, self.max_size - len(self.special_tokens))]
        self._id_to_token = list(self.special_tokens) + candidates
        self._token_to_id = {tok: i for i, tok in enumerate(self._id_to_token)}
        self._fitted = True
        return self

    def encode(self, token: str) -> int:
        """Maps ``token`` to its ID, falling back to ``<unk>`` when configured."""
        idx = self._token_to_id.get(token)
        if idx is not None:
            return idx
        if "<unk>" in self._token_to_id:
            return self._token_to_id["<unk>"]
        raise KeyError(
            f"Unknown token {token!r} and no '<unk>' token configured in RuntimeVocab."
        )

    def decode(self, idx: int) -> str:
        """Maps an integer ID back to its token string."""
        if idx < 0 or idx >= len(self._id_to_token):
            raise IndexError(
                f"Token index {idx} out of range for vocab of size {len(self._id_to_token)}."
            )
        return self._id_to_token[idx]

    def id_to_token(self, idx: int) -> str:
        """Alias for :meth:`decode`."""
        return self.decode(idx)

    def size(self) -> int:
        """Returns the total vocabulary size including special tokens."""
        return len(self._id_to_token)

    def non_special_tokens(self) -> list[str]:
        """Returns all non-special tokens in deterministic ID order."""
        n_special = len(self.special_tokens)
        return list(self._id_to_token[n_special:])

    def to_dict(self) -> dict[str, int]:
        """Returns a copy of the ``token -> int_id`` mapping."""
        return dict(self._token_to_id)

    def __len__(self) -> int:
        return len(self._id_to_token)

    def __contains__(self, token: object) -> bool:
        return token in self._token_to_id

    def __repr__(self) -> str:
        return (
            f"RuntimeVocab(size={len(self._id_to_token)}, "
            f"min_freq={self.min_freq}, max_size={self.max_size})"
        )
