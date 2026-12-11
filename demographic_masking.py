"""Compatibility imports for the original demographic masking experiment."""

from pyhealth.tasks._hurtful_words_masking import ARMS, RULE_VERSION, TARGETS
from pyhealth.tasks._hurtful_words_masking import (
    _demographic_spans as demographic_spans,
)
from pyhealth.tasks._hurtful_words_masking import _MaskingChunker as MaskingChunker

__all__ = ["ARMS", "RULE_VERSION", "TARGETS", "MaskingChunker", "demographic_spans"]
