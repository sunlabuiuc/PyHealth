"""Unit tests verifying generator checkpoint loading rejects arbitrary pickled objects."""

import os
import pickle
import tempfile
import unittest

import torch
from torch import nn

from pyhealth.models.generators.corgan import CorGAN
from pyhealth.models.generators.gpt2 import GPT2
from pyhealth.models.generators.halo import HALO
from pyhealth.models.generators.medgan import MedGAN
from pyhealth.models.generators.promptehr import PromptEHR


class _MaliciousPayload:
    """Custom class that must be rejected by torch.load(..., weights_only=True)."""

    def __init__(self, marker: str = "unsafe"):
        self.marker = marker


def _save_unsafe_checkpoint(path: str) -> None:
    torch.save({"payload": _MaliciousPayload()}, path)


def _bare_module(cls):
    obj = cls.__new__(cls)
    nn.Module.__init__(obj)
    obj._dummy_param = nn.Parameter(torch.empty(0))
    return obj


class TestGeneratorWeightsOnly(unittest.TestCase):
    def test_corgan_rejects_pickled_object(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "bad.pt")
            _save_unsafe_checkpoint(ckpt)
            model = _bare_module(CorGAN)
            with self.assertRaises(pickle.UnpicklingError):
                model.load_model(ckpt)

    def test_medgan_rejects_pickled_object(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "bad.pt")
            _save_unsafe_checkpoint(ckpt)
            model = _bare_module(MedGAN)
            with self.assertRaises(pickle.UnpicklingError):
                model.load_model(ckpt)

    def test_gpt2_rejects_pickled_object(self):
        with tempfile.TemporaryDirectory() as tmp:
            _save_unsafe_checkpoint(os.path.join(tmp, "gpt2_model"))
            model = _bare_module(GPT2)
            model.save_dir = tmp
            model._lr = 1e-3
            model.gpt2 = nn.Linear(1, 1)
            with self.assertRaises(pickle.UnpicklingError):
                model.train_model(train_dataset=None, device="cpu")

    def test_halo_rejects_pickled_object(self):
        with tempfile.TemporaryDirectory() as tmp:
            _save_unsafe_checkpoint(os.path.join(tmp, "halo_model"))
            model = _bare_module(HALO)
            model.save_dir = tmp
            model._lr = 1e-3
            model.halo_model = nn.Linear(1, 1)
            with self.assertRaises(pickle.UnpicklingError):
                model.train_model(train_dataset=None, device="cpu")

    def test_promptehr_rejects_pickled_object(self):
        with tempfile.TemporaryDirectory() as tmp:
            _save_unsafe_checkpoint(os.path.join(tmp, "promptehr_model"))
            model = _bare_module(PromptEHR)
            model.save_dir = tmp
            model._lr = 1e-3
            model._param = nn.Parameter(torch.zeros(1))
            with self.assertRaises(pickle.UnpicklingError):
                model.train_model(train_dataset=None, device="cpu")


if __name__ == "__main__":
    unittest.main()
