"""Signal ablations for SleepApneaDetection, on small synthetic tensors.

Contributors:
    Kyle Tanis (kjtanis2@illinois.edu)
    Emma Kong (ekong5@illinois.edu)
    Irfan Hussain (irfanh2@illinois.edu)

Paper:
    Fayyaz, H., Strang, A. and Beheshti, R. "Bringing At-home Pediatric Sleep
    Apnea Testing Closer to Reality: A Multi-modal Transformer Approach."
    Proceedings of the Machine Learning for Healthcare Conference, PMLR
    219:167-185, 2023. https://proceedings.mlr.press/v219/fayyaz23a.html
"""

import math
import unittest

import torch

from pyhealth.tasks import SleepApneaDetection
from pyhealth.tasks.sleep_apnea_ablations import (
    AddNoise,
    ComposeAblations,
    DropModalities,
    MaskSegments,
    PermuteTime,
)

# 8 Hz and 10 s windows keep the tensors small: 80 samples, 10 segments of 1 s.
TASK = SleepApneaDetection(
    modalities=["resp", "spo2", "ecg"], sampling_rate=8.0, window_seconds=10
)
CHANNELS = TASK.channel_names  # resp, spo2, ecg_rri, ecg_r_amplitude
N_TIMES = 80
RESP, SPO2 = 0, 1
ECG = [2, 3]


def make_batch(n: int = 6) -> torch.Tensor:
    """Distinct, non-constant values in every channel of every window."""
    values = torch.arange(n * len(CHANNELS) * N_TIMES, dtype=torch.float32)
    return values.reshape(n, len(CHANNELS), N_TIMES) + 1.0


def seeded(seed: int = 0) -> torch.Generator:
    """A CPU generator with a fixed seed."""
    return torch.Generator().manual_seed(seed)


class TestValidation(unittest.TestCase):
    """Bad modalities, shapes and parameters are rejected."""

    def test_rejects_modalities_the_task_does_not_output(self) -> None:
        for bad in ([], ["eeg"], ["spo2", "spo2"], ["oxygen"]):
            with self.subTest(modalities=bad), self.assertRaises(ValueError):
                DropModalities(TASK, bad)

    def test_rejects_wrong_signal_shape(self) -> None:
        drop = DropModalities(TASK, ["spo2"])
        for shape in ((N_TIMES,), (3, N_TIMES), (2, 5, N_TIMES), (1, 2, 4, N_TIMES)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                drop(torch.zeros(shape))

    def test_rejects_bad_parameters(self) -> None:
        with self.assertRaises(ValueError):
            MaskSegments(TASK, ["spo2"], missing_ratio=1.5)
        with self.assertRaises(ValueError):
            MaskSegments(TASK, ["spo2"], missing_ratio=0.5, segment_seconds=0.01)
        with self.assertRaises(ValueError):
            AddNoise(TASK, ["spo2"], snr_db=float("nan"))

    def test_rejects_segments_that_do_not_divide_the_window(self) -> None:
        permute = PermuteTime(TASK, ["spo2"], segment_seconds=3.0)
        with self.assertRaises(ValueError):
            permute(make_batch())


class TestCommonBehaviour(unittest.TestCase):
    """Behaviour every ablation shares."""

    ABLATIONS = (
        DropModalities(TASK, ["spo2"]),
        MaskSegments(TASK, ["spo2", "ecg"], missing_ratio=0.3),
        AddNoise(TASK, ["spo2"], snr_db=0.0),
        PermuteTime(TASK, ["spo2", "ecg"]),
    )

    def test_input_unchanged_and_shape_kept(self) -> None:
        for ablation in self.ABLATIONS:
            with self.subTest(ablation=type(ablation).__name__):
                x = make_batch()
                before = x.clone()
                out = ablation(x, seeded())
                self.assertTrue(torch.equal(x, before))
                self.assertEqual(out.shape, x.shape)
                self.assertEqual(out.dtype, x.dtype)

    def test_untouched_modalities_are_unchanged(self) -> None:
        for ablation in self.ABLATIONS:
            with self.subTest(ablation=type(ablation).__name__):
                x = make_batch()
                self.assertTrue(torch.equal(ablation(x, seeded())[:, RESP], x[:, RESP]))

    def test_same_seed_same_result(self) -> None:
        for ablation in self.ABLATIONS:
            with self.subTest(ablation=type(ablation).__name__):
                x = make_batch()
                self.assertTrue(
                    torch.equal(ablation(x, seeded(3)), ablation(x, seeded(3)))
                )

    def test_single_window_matches_batch_of_one(self) -> None:
        for ablation in self.ABLATIONS:
            with self.subTest(ablation=type(ablation).__name__):
                x = make_batch(1)
                single = ablation(x[0], seeded(5))
                self.assertEqual(single.shape, x[0].shape)
                self.assertTrue(torch.equal(single, ablation(x, seeded(5))[0]))


class TestDropModalities(unittest.TestCase):
    """DropModalities fills whole modalities."""

    def test_fills_both_ecg_channels(self) -> None:
        out = DropModalities(TASK, ["ecg"], fill_value=-1.0)(make_batch())
        self.assertTrue(torch.all(out[:, ECG] == -1.0))
        self.assertTrue(torch.equal(out[:, SPO2], make_batch()[:, SPO2]))

    def test_per_channel_fill_uses_each_channels_value(self) -> None:
        # resp, spo2, ecg_rri, ecg_r_amplitude, e.g. training means
        means = torch.tensor([-0.9, 97.5, 0.65, 950.5])
        out = DropModalities(TASK, ["spo2", "ecg"], fill_value=means)(make_batch())
        self.assertTrue(torch.all(out[:, SPO2] == 97.5))
        self.assertTrue(torch.all(out[:, 2] == 0.65))
        self.assertTrue(torch.all(out[:, 3] == 950.5))
        self.assertTrue(torch.equal(out[:, RESP], make_batch()[:, RESP]))

    def test_fill_accepts_a_list_or_a_model_style_buffer(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0]
        buffer = torch.tensor(values).view(1, 4, 1)  # like normalization.mean
        for fill in (values, buffer):
            with self.subTest(fill=type(fill).__name__):
                out = DropModalities(TASK, ["spo2"], fill_value=fill)(make_batch())
                self.assertTrue(torch.all(out[:, SPO2] == 2.0))

    def test_rejects_wrong_length_or_non_finite_fill(self) -> None:
        for fill in (
            [1.0, 2.0],
            torch.zeros(2, 4, 1),
            float("nan"),
            [0, 0, 0, math.inf],
        ):
            with self.subTest(fill=fill), self.assertRaises(ValueError):
                DropModalities(TASK, ["spo2"], fill_value=fill)


class TestMaskSegments(unittest.TestCase):
    """MaskSegments blanks whole segments at the requested rate."""

    def test_masks_the_requested_share_of_whole_segments(self) -> None:
        x = make_batch()
        out = MaskSegments(TASK, ["spo2"], missing_ratio=0.3)(x, seeded())
        masked = (out[:, SPO2] == 0).reshape(len(x), 10, 8)
        # Each window loses exactly 3 of its 10 segments, each one entirely.
        self.assertTrue(torch.all(masked.all(dim=2).sum(dim=1) == 3))
        self.assertTrue(torch.equal(masked.any(dim=2), masked.all(dim=2)))
        kept = ~masked.reshape(len(x), N_TIMES)
        self.assertTrue(torch.equal(out[:, SPO2][kept], x[:, SPO2][kept]))

    def test_ecg_channels_share_a_mask_but_windows_do_not(self) -> None:
        out = MaskSegments(TASK, ["ecg"], missing_ratio=0.5)(make_batch(), seeded())
        masks = out[:, ECG] == 0
        self.assertTrue(torch.equal(masks[:, 0], masks[:, 1]))
        self.assertFalse(all(torch.equal(masks[0, 0], m) for m in masks[1:, 0]))

    def test_ratio_zero_and_one(self) -> None:
        x = make_batch()
        self.assertTrue(torch.equal(MaskSegments(TASK, ["spo2"], 0.0)(x), x))
        self.assertTrue(torch.all(MaskSegments(TASK, ["spo2"], 1.0)(x)[:, SPO2] == 0))

    def test_per_channel_fill_in_masked_segments_only(self) -> None:
        x = make_batch()
        means = torch.tensor([-0.9, 97.5, 0.65, 950.5])
        mask = MaskSegments(TASK, ["spo2", "ecg"], 0.3, fill_value=means)
        out = mask(x, seeded())
        for channel, value in ((SPO2, 97.5), (2, 0.65), (3, 950.5)):
            filled = out[:, channel] == value
            # 3 of 10 one-second segments (8 samples each) per window
            self.assertTrue(torch.all(filled.sum(dim=1) == 24))
            self.assertTrue(
                torch.equal(out[:, channel][~filled], x[:, channel][~filled])
            )
        # Both ECG channels are filled in the same segments.
        self.assertTrue(torch.equal(out[:, 2] == 0.65, out[:, 3] == 950.5))


class TestAddNoise(unittest.TestCase):
    """AddNoise scales its noise to the signal-to-noise ratio."""

    def test_noise_power_follows_snr(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(200, len(CHANNELS), N_TIMES) * 3.0
        for snr_db in (0.0, 10.0):
            with self.subTest(snr_db=snr_db):
                out = AddNoise(TASK, ["spo2"], snr_db=snr_db)(x, seeded())
                noise = out[:, SPO2] - x[:, SPO2]
                ratio = x[:, SPO2].var() / noise.var()
                self.assertAlmostEqual(
                    ratio.item(), 10 ** (snr_db / 10), delta=0.1 * 10 ** (snr_db / 10)
                )

    def test_constant_channel_gets_no_noise(self) -> None:
        x = make_batch()
        x[:, SPO2] = 97.0
        out = AddNoise(TASK, ["spo2"], snr_db=-10.0)(x, seeded())
        self.assertTrue(torch.all(out[:, SPO2] == 97.0))


class TestPermuteTime(unittest.TestCase):
    """PermuteTime reorders whole segments."""

    def test_reorders_whole_segments_and_keeps_values(self) -> None:
        x = make_batch()
        out = PermuteTime(TASK, ["spo2"], segment_seconds=2.0)(x, seeded())
        original = x[:, SPO2].reshape(len(x), 5, 16)
        shuffled = out[:, SPO2].reshape(len(x), 5, 16)
        for w in range(len(x)):
            self.assertEqual(
                sorted(map(tuple, shuffled[w].tolist())),
                sorted(map(tuple, original[w].tolist())),
            )
        self.assertFalse(torch.equal(out[:, SPO2], x[:, SPO2]))

    def test_ecg_channels_share_an_order(self) -> None:
        x = make_batch()
        out = PermuteTime(TASK, ["ecg"])(x, seeded())
        # Within a window, channel 3 is channel 2 plus a constant offset.
        offset = x[:, 3] - x[:, 2]
        self.assertTrue(torch.equal(out[:, 3] - out[:, 2], offset))


class TestComposeAblations(unittest.TestCase):
    """ComposeAblations chains ablations with one generator."""

    def test_applies_in_order(self) -> None:
        x = make_batch()
        composed = ComposeAblations(
            [
                DropModalities(TASK, ["resp"]),
                MaskSegments(TASK, ["spo2"], missing_ratio=0.2),
            ]
        )
        out = composed(x, seeded(1))
        g = seeded(1)
        expected = MaskSegments(TASK, ["spo2"], 0.2)(
            DropModalities(TASK, ["resp"])(x, g), g
        )
        self.assertTrue(torch.equal(out, expected))
        self.assertTrue(torch.all(out[:, RESP] == 0))

    def test_empty_returns_a_copy(self) -> None:
        x = make_batch()
        out = ComposeAblations([])(x)
        self.assertTrue(torch.equal(out, x))
        self.assertIsNot(out, x)


if __name__ == "__main__":
    unittest.main()
