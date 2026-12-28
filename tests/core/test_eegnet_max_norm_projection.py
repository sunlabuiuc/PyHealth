"""The max-norm projection of EEGNet writes weights only when they are really too large."""

import unittest

import torch

from pyhealth.models.eegnet import _project_to_max_norm


class TestProjectToMaxNorm(unittest.TestCase):
    def test_slices_above_the_maximum_are_rescaled(self):
        torch.manual_seed(0)
        weight = torch.randn(64, 3) * 5
        _project_to_max_norm(weight, 0.25)
        self.assertLessEqual(float(weight.norm(dim=1).max()), 0.25 * (1 + 1e-5))

    def test_a_second_projection_does_not_write(self):
        # renorm leaves some norms one float step above the maximum (64x3 at 0.25 does).
        for shape, limit in (((64, 3), 0.25), ((16, 1, 1, 64), 1.0), ((8, 16, 22, 1), 1.0)):
            torch.manual_seed(0)
            weight = torch.randn(*shape) * 5
            _project_to_max_norm(weight, limit)
            version = weight._version
            _project_to_max_norm(weight, limit)
            self.assertEqual(weight._version, version, shape)

    def test_slices_within_the_maximum_are_left_alone(self):
        weight = torch.full((4, 3), 0.1)
        before = weight.clone()
        version = weight._version
        _project_to_max_norm(weight, 1.0)
        self.assertTrue(torch.equal(weight, before))
        self.assertEqual(weight._version, version)

    def test_only_the_oversized_slices_change(self):
        weight = torch.tensor([[3.0, 4.0], [0.3, 0.4]])
        _project_to_max_norm(weight, 1.0)
        self.assertTrue(torch.allclose(weight[0], torch.tensor([0.6, 0.8])))
        self.assertTrue(torch.equal(weight[1], torch.tensor([0.3, 0.4])))

    def test_a_slice_just_over_the_maximum_is_still_rescaled(self):
        weight = torch.tensor([[1.01, 0.0]])
        _project_to_max_norm(weight, 1.0)
        self.assertAlmostEqual(float(weight.norm()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
