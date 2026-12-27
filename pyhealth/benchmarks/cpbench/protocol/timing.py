"""Time a method's calibration and prediction without changing any adapter."""

import contextlib
import functools
import time

import torch

from pyhealth.calib.base_classes import SetPredictor


TIMING_KEYS = ("calibration_seconds", "prediction_seconds")
_PHASES = (("fit", TIMING_KEYS[0]), ("calibrate", TIMING_KEYS[0]), ("forward", TIMING_KEYS[1]))


def _synchronize():
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()


@contextlib.contextmanager
def method_timing(method_class):
    """Add up the time spent in ``method_class`` while the block runs.

    Yields a dict whose ``calibration_seconds`` covers ``fit`` and ``calibrate`` and
    whose ``prediction_seconds`` covers ``forward``. A call made from inside another
    timed call counts once, in the outer one. With cached model outputs, the times
    are those of the conformal procedure alone, not of the model.

    Examples:
        >>> class Method:
        ...     def calibrate(self): pass
        ...     def forward(self): return 1
        >>> with method_timing(Method) as seconds:
        ...     Method().calibrate()
        >>> seconds["calibration_seconds"] > 0, seconds["prediction_seconds"]
        (True, 0.0)
    """
    seconds = dict.fromkeys(TIMING_KEYS, 0.0)
    running = []

    def timed(function, key):
        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            if running:
                return function(*args, **kwargs)
            running.append(key)
            _synchronize()
            start = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                _synchronize()
                seconds[key] += time.perf_counter() - start
                running.pop()

        return wrapper

    originals = {}
    for name, key in _PHASES:
        # SetPredictor refuses binary models when a subclass replaces forward(), so
        # for a predictor that inherits it, time the _predict() it calls instead.
        if name == "forward" and getattr(method_class, "forward", None) is SetPredictor.forward:
            name = "_predict"
        function = getattr(method_class, name, None)
        if function is not None:
            originals[name] = method_class.__dict__.get(name)
            setattr(method_class, name, timed(function, key))
    try:
        yield seconds
    finally:
        for name, original in originals.items():
            if original is None:  # it was inherited
                delattr(method_class, name)
            else:
                setattr(method_class, name, original)
