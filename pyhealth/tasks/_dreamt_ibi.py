"""Optional epochwise NeuroKit2 IBI preprocessing for DREAMT."""

import numpy as np


def _extract_epoch_ibi(
    bvp: np.ndarray,
    sampling_rate: float,
    max_ibi: float,
) -> np.ndarray:
    """Extract sample-level IBI values using NeuroKit2.

    Missing or invalid intervals are represented by NaN.
    """
    try:
        import neurokit2 as nk
    except ImportError as exc:
        raise ImportError(
            "BVP processing requires NeuroKit2. "
            "Install it with `pip install neurokit2`."
        ) from exc

    result = np.full(len(bvp), np.nan, dtype=np.float32)

    if bvp.ndim != 1 or len(bvp) == 0 or not np.isfinite(bvp).all() or np.ptp(bvp) == 0:
        return result

    _, info = nk.ppg_process(bvp, sampling_rate=sampling_rate)
    peaks = np.asarray(info["PPG_Peaks"], dtype=int)

    if (
        peaks.ndim != 1
        or len(peaks) < 2
        or (peaks < 0).any()
        or (peaks >= len(bvp)).any()
        or (np.diff(peaks) <= 0).any()
    ):
        return result

    intervals = np.diff(peaks) / sampling_rate

    for index, interval in enumerate(intervals):
        if 0 < interval < max_ibi:
            result[peaks[index] : peaks[index + 1]] = interval

    return result


def _contextual_epoch_ibi(
    bvp: np.ndarray,
    timestamps: np.ndarray | None,
    start: int,
    end: int,
    sampling_rate: float,
    max_ibi: float,
    context_seconds: int,
) -> np.ndarray:
    """Extract one epoch with optional surrounding BVP context.

    Invalid context falls back to independent epochwise extraction.
    Positive context uses future samples and is retrospective.
    """
    baseline = _extract_epoch_ibi(bvp[start:end], sampling_rate, max_ibi)

    if context_seconds == 0 or timestamps is None:
        return baseline

    if timestamps.shape != bvp.shape:
        return baseline

    context_samples = int(round(context_seconds * sampling_rate))
    left = max(0, start - context_samples)
    right = min(len(bvp), end + context_samples)

    segment = bvp[left:right]
    segment_times = timestamps[left:right]

    if not (
        np.isfinite(segment).all()
        and np.isfinite(segment_times).all()
        and np.allclose(
            np.diff(segment_times),
            1.0 / sampling_rate,
            atol=0.0001,
            rtol=0,
        )
    ):
        return baseline

    try:
        expanded = _extract_epoch_ibi(segment, sampling_rate, max_ibi)
    except ImportError:
        raise
    except Exception:  # noqa: BLE001
        return baseline

    if expanded.shape != segment.shape:
        return baseline

    candidate = expanded[start - left : end - left]

    if candidate.shape != baseline.shape:
        return baseline

    valid = candidate[~np.isnan(candidate)]

    if not (np.isfinite(valid).all() and (valid > 0).all() and (valid < max_ibi).all()):
        return baseline

    if valid.size == 0 and np.isfinite(baseline).any():
        return baseline

    return candidate.astype(np.float32, copy=False)
