"""Counter-based per-row randomness for randomized conformal scores.

This module only adds the utility: nothing in PyHealth uses it yet, and the
randomized scores still draw from a stateful generator. It is kept free of any
``pyhealth`` imports so that :mod:`pyhealth.calib.base_classes` and
:mod:`pyhealth.calib.predictionset.scores` can adopt it later without an import
cycle.
"""

from typing import ClassVar

import numpy as np

__all__ = ["RowStream"]


_GOLDEN = 0x9E3779B97F4A7C15
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)
_MASK64 = (1 << 64) - 1


def _splitmix64(x) -> np.ndarray:
    """SplitMix64 finalizer (Steele, Lea, and Flood 2014), vectorised over uint64.

    A bijective integer hash with excellent avalanche behaviour; used here as
    a counter-based generator, i.e. ``value = hash(key, counter)``.
    """
    with np.errstate(over="ignore"):
        z = np.asarray(x, dtype=np.uint64) + np.uint64(_GOLDEN)
        z = (z ^ (z >> np.uint64(30))) * _MIX1
        z = (z ^ (z >> np.uint64(27))) * _MIX2
        return z ^ (z >> np.uint64(31))


class RowStream:
    """Counter-based, per-row randomness for randomized scores (APS).

    The randomized APS score needs, for every example, a Uniform(0, 1) draw
    ``U`` and tie-breaking noise. A stateful ``numpy`` generator consumes its
    state in call order, so the draw a row receives depends on how the data
    was batched and on how many passes were made before it: the same
    calibrated predictor then returns different sets for the same input
    (about 5-7% of set entries differ across batch sizes or repeated
    inference). This class instead makes the draws a *pure function of
    (seed, stream, row position, column)*:

    * row ``i`` of a pass always receives the same values, whatever the
      batch size;
    * calibration (``"cal"``) and inference (``"inf"``) use independent
      streams, so a test row never reuses a calibration row's ``U``;
    * :meth:`reset` rewinds the inference stream, so a caller that resets
      before each pass gets identical sets from repeated passes in dataset
      order.

    Position, not content or sample id, is the key on purpose: models with
    discrete outputs (trees, forests) emit many identical probability rows,
    and content-keyed draws would give them the same ``U`` and defeat the
    randomization that makes APS coverage exact. The one assumption is that
    passes visit rows in a fixed order (``shuffle=False``), which every
    conformal evaluation already requires.

    Any other attribute (``permutation``, ``uniform``, ...) is delegated to a
    seeded ``numpy`` ``Generator``, so existing code that treats the stream as
    a generator keeps working; :meth:`reset` of ``"cal"`` also rewinds it.

    Args:
        seed: Non-negative int. ``None`` draws fresh OS entropy, so separate
            instances differ while one instance stays self-consistent.

    Examples:
        >>> import numpy as np
        >>> a = RowStream(7).draw(6, 3, "inf")
        >>> s = RowStream(7)
        >>> b = np.vstack([s.draw(2, 3, "inf"), s.draw(4, 3, "inf")])
        >>> bool(np.array_equal(a, b))   # batching does not matter
        True
    """

    STREAMS: ClassVar[dict[str, int]] = {"cal": 1, "inf": 2}

    def __init__(self, seed: int | None = None) -> None:
        if seed is None:
            seed = int(np.random.SeedSequence().generate_state(1, dtype=np.uint64)[0])
        self.seed = int(seed)
        self._base = int(_splitmix64(np.uint64(self.seed & _MASK64)))
        self._gen = np.random.default_rng(self.seed)
        self._pos = {name: 0 for name in self.STREAMS}

    def draw(self, n: int, m: int, stream: str = "inf") -> np.ndarray:
        """Uniforms in [0, 1) of shape ``(n, m)`` for the next ``n`` rows."""
        if stream not in self.STREAMS:
            raise ValueError(f"stream must be one of {sorted(self.STREAMS)}, got {stream!r}")
        key = _splitmix64(np.uint64((self._base ^ (self.STREAMS[stream] * _GOLDEN)) & _MASK64))
        rows = np.arange(self._pos[stream], self._pos[stream] + n, dtype=np.uint64)
        row_hash = _splitmix64(key + rows)
        cols = np.arange(m, dtype=np.uint64)
        with np.errstate(over="ignore"):
            z = _splitmix64(row_hash[:, None] ^ (cols[None, :] * _MIX2))
        self._pos[stream] += n
        return (z >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))

    def reset(self, stream: str | None = None) -> None:
        """Rewind one stream (or both). ``"cal"`` also reseeds the generator."""
        for name in (self.STREAMS if stream is None else [stream]):
            self._pos[name] = 0
        if stream in (None, "cal"):
            self._gen = np.random.default_rng(self.seed)

    def __getattr__(self, name):
        if name.startswith("__") or name == "_gen":
            raise AttributeError(name)
        return getattr(self._gen, name)
