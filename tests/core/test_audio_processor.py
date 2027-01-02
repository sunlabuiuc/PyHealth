import sys
import unittest
import tempfile
import os
from pathlib import Path
from types import ModuleType
from unittest import mock
import torch
import numpy as np

try:
    import torchaudio

    TORCHAUDIO_AVAILABLE = True
except ImportError:
    TORCHAUDIO_AVAILABLE = False

from pyhealth.processors.audio_processor import AudioProcessor


@unittest.skipUnless(TORCHAUDIO_AVAILABLE, "torchaudio not available")
class TestAudioProcessor(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.sample_rate = 4000

        # Create a mono audio file (1 second)
        mono_waveform = torch.randn(1, self.sample_rate)  # 1 channel, 1 second
        self.mono_path = os.path.join(self.temp_dir, "test_mono.wav")
        torchaudio.save(self.mono_path, mono_waveform, self.sample_rate)

        # Create a stereo audio file (1 second)
        stereo_waveform = torch.randn(2, self.sample_rate)  # 2 channels, 1 second
        self.stereo_path = os.path.join(self.temp_dir, "test_stereo.wav")
        torchaudio.save(self.stereo_path, stereo_waveform, self.sample_rate)

        # Create a short audio file (0.5 seconds)
        short_waveform = torch.randn(1, self.sample_rate // 2)
        self.short_path = os.path.join(self.temp_dir, "test_short.wav")
        torchaudio.save(self.short_path, short_waveform, self.sample_rate)

        # Create audio with different sample rate
        diff_sr = 8000
        diff_waveform = torch.randn(1, diff_sr)
        self.diff_sr_path = os.path.join(self.temp_dir, "test_diff_sr.wav")
        torchaudio.save(self.diff_sr_path, diff_waveform, diff_sr)

    def tearDown(self):
        # Clean up temporary files
        import shutil

        shutil.rmtree(self.temp_dir)

    def test_init_default(self):
        processor = AudioProcessor()
        self.assertEqual(processor.sample_rate, 4000)
        self.assertEqual(processor.duration, 20.0)
        self.assertTrue(processor.to_mono)
        self.assertFalse(processor.normalize)
        self.assertIsNone(processor.mean)
        self.assertIsNone(processor.std)
        self.assertIsNone(processor.n_mels)
        self.assertEqual(processor.n_fft, 400)
        self.assertIsNone(processor.hop_length)

    def test_init_custom(self):
        processor = AudioProcessor(
            sample_rate=2000,
            duration=2.0,
            to_mono=False,
            normalize=True,
            mean=0.0,
            std=1.0,
            n_mels=80,
            n_fft=512,
            hop_length=160,
        )
        self.assertEqual(processor.sample_rate, 2000)
        self.assertEqual(processor.duration, 2.0)
        self.assertFalse(processor.to_mono)
        self.assertTrue(processor.normalize)
        self.assertEqual(processor.mean, 0.0)
        self.assertEqual(processor.std, 1.0)
        self.assertEqual(processor.n_mels, 80)
        self.assertEqual(processor.n_fft, 512)
        self.assertEqual(processor.hop_length, 160)

    def test_init_normalize_without_mean_std(self):
        processor = AudioProcessor(normalize=True)
        # Should not raise error, and mean/std should be None initially
        self.assertIsNone(processor.mean)
        self.assertIsNone(processor.std)

    def test_init_mean_std_without_normalize(self):
        with self.assertRaises(ValueError):
            AudioProcessor(mean=0.0, std=1.0)

    def test_process_mono_default(self):
        processor = AudioProcessor(duration=None)
        result = processor.process(self.mono_path)

        # Should be tensor
        self.assertIsInstance(result, torch.Tensor)
        # Should be mono (1 channel)
        self.assertEqual(result.shape[0], 1)
        # Should be 1 second at 16000 Hz
        self.assertEqual(result.shape[1], 4000)

    def test_process_stereo_to_mono(self):
        processor = AudioProcessor(duration=None, to_mono=True)
        result = processor.process(self.stereo_path)

        # Should convert to mono
        self.assertEqual(result.shape[0], 1)
        self.assertEqual(result.shape[1], 4000)

    def test_process_stereo_keep_stereo(self):
        processor = AudioProcessor(duration=None, to_mono=False)
        result = processor.process(self.stereo_path)

        # Should keep stereo
        self.assertEqual(result.shape[0], 2)
        self.assertEqual(result.shape[1], 4000)

    def test_process_resample(self):
        processor = AudioProcessor(sample_rate=8000, duration=None)
        result = processor.process(self.mono_path)

        # Should be resampled
        self.assertEqual(result.shape[1], 8000)  # 0.5 seconds at 8000 Hz

    def test_process_different_input_sr(self):
        processor = AudioProcessor(sample_rate=16000, duration=None)
        result = processor.process(self.diff_sr_path)

        # Should be resampled to 16000 Hz
        self.assertEqual(result.shape[1], 16000)

    def test_process_duration_truncate(self):
        processor = AudioProcessor(duration=0.5)  # 0.5 seconds
        result = processor.process(self.mono_path)

        # Should be truncated
        self.assertEqual(result.shape[1], 2000)  # 0.5 * 4000

    def test_process_duration_pad(self):
        processor = AudioProcessor(duration=2.0)  # 2 seconds
        result = processor.process(self.short_path)

        # Should be padded
        self.assertEqual(result.shape[1], 8000)  # 2.0 * 4000

    def test_process_mel_spectrogram(self):
        processor = AudioProcessor(n_mels=80, hop_length=160)
        result = processor.process(self.mono_path)

        # Should be mel spectrogram
        self.assertEqual(result.shape[0], 1)  # 1 channel
        self.assertEqual(result.shape[1], 80)  # n_mels
        # Time dimension depends on hop_length

    def test_process_normalize(self):
        processor = AudioProcessor(normalize=True, mean=0.0, std=1.0)
        result = processor.process(self.mono_path)

        # Should be normalized
        self.assertIsInstance(result, torch.Tensor)
        # Values should be normalized (roughly)
        self.assertTrue(torch.all(result >= -10))  # Allow some tolerance
        self.assertTrue(torch.all(result <= 10))

    def test_process_normalize_compute_mean_std(self):
        processor = AudioProcessor(duration=None, normalize=True)
        result = processor.process(self.mono_path)

        # Should be normalized with the mean and std of this recording
        self.assertIsInstance(result, torch.Tensor)
        self.assertAlmostEqual(result.mean().item(), 0.0, places=4)
        self.assertAlmostEqual(result.std().item(), 1.0, places=4)

    def test_process_normalize_does_not_depend_on_earlier_recordings(self):
        quiet_path = os.path.join(self.temp_dir, "test_quiet.wav")
        quiet_waveform = 0.01 * torch.randn(1, self.sample_rate)
        torchaudio.save(quiet_path, quiet_waveform, self.sample_rate)

        expected = AudioProcessor(duration=None, normalize=True).process(quiet_path)

        processor = AudioProcessor(duration=None, normalize=True)
        processor.process(self.mono_path)
        result = processor.process(quiet_path)

        self.assertTrue(torch.equal(result, expected))
        self.assertAlmostEqual(result.std().item(), 1.0, places=4)
        self.assertIsNone(processor.mean)
        self.assertIsNone(processor.std)

    def test_process_normalize_silent_recording(self):
        silent_path = os.path.join(self.temp_dir, "test_silent.wav")
        silent_waveform = torch.zeros(1, self.sample_rate)
        torchaudio.save(silent_path, silent_waveform, self.sample_rate)

        processor = AudioProcessor(duration=None, normalize=True)
        result = processor.process(silent_path)

        self.assertTrue(torch.equal(result, silent_waveform))

    def test_process_invalid_path(self):
        processor = AudioProcessor()
        with self.assertRaises(FileNotFoundError):
            processor.process("/nonexistent/path/audio.wav")

    def test_process_path_object(self):
        processor = AudioProcessor(duration=None)
        result = processor.process(Path(self.mono_path))

        self.assertIsInstance(result, torch.Tensor)
        self.assertEqual(result.shape[0], 1)
        self.assertEqual(result.shape[1], 4000)

    def test_repr(self):
        processor = AudioProcessor()
        repr_str = repr(processor)
        self.assertIn("AudioProcessor", repr_str)
        self.assertIn("sample_rate=4000", repr_str)
        self.assertIn("to_mono=True", repr_str)
        self.assertIn("normalize=False", repr_str)


class TestAudioProcessorWithoutTorchaudio(unittest.TestCase):
    """Tests that replace torchaudio with a fake, so they run without it.

    The fake returns the waveform set by each test instead of reading a file.
    """

    def setUp(self):
        fake = ModuleType("torchaudio")
        fake.transforms = ModuleType("torchaudio.transforms")
        fake.load = lambda path: (self.waveforms[path.name], 4000)
        fake.transforms.Resample = mock.Mock(return_value=lambda x: x[:, ::2])
        fake.transforms.MelSpectrogram = mock.Mock(
            return_value=lambda x: x.reshape(1, 4, -1)
        )
        self.transforms = fake.transforms

        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.temp_dir = Path(temp_dir.name)
        self.waveforms = {}

        patcher = mock.patch.dict(
            sys.modules,
            {"torchaudio": fake, "torchaudio.transforms": fake.transforms},
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _process(self, processor, waveform, name="recording.wav"):
        self.waveforms[name] = waveform
        (self.temp_dir / name).touch()
        return processor.process(self.temp_dir / name)

    def test_normalize_each_recording_on_its_own(self):
        loud = torch.tensor([[1.0, 3.0, 5.0, 7.0]])
        quiet = 0.01 * loud + 2.0

        processor = AudioProcessor(duration=None, normalize=True)
        first = self._process(processor, loud, "loud.wav")
        second = self._process(processor, quiet, "quiet.wav")

        expected = (loud - loud.mean()) / loud.std()
        self.assertTrue(torch.allclose(first, expected))
        self.assertTrue(torch.allclose(second, expected, atol=1e-4))
        self.assertIsNone(processor.mean)
        self.assertIsNone(processor.std)

    def test_normalize_with_given_mean_and_std(self):
        processor = AudioProcessor(duration=None, normalize=True, mean=1.0, std=2.0)
        result = self._process(processor, torch.tensor([[1.0, 3.0, 5.0]]))
        self.assertTrue(torch.equal(result, torch.tensor([[0.0, 1.0, 2.0]])))

    def test_normalize_constant_recordings(self):
        processor = AudioProcessor(duration=None, normalize=True)
        for level in (0.0, 0.1, -0.3):
            with self.subTest(level=level):
                result = self._process(processor, torch.full((1, 4001), level))
                self.assertLess(result.abs().max().item(), 1e-6)

    def test_normalize_very_quiet_recording(self):
        processor = AudioProcessor(duration=None, normalize=True)
        result = self._process(processor, 1e-10 * torch.tensor([[1.0, 2.0, 3.0]]))
        self.assertAlmostEqual(result.std().item(), 1.0, places=4)

    def test_mono_and_duration(self):
        stereo = torch.tensor([[1.0] * 8, [3.0] * 8])

        shorter = self._process(AudioProcessor(duration=4 / 4000), stereo)
        self.assertTrue(torch.equal(shorter, torch.full((1, 4), 2.0)))

        longer = self._process(AudioProcessor(duration=10 / 4000), stereo)
        self.assertTrue(torch.equal(longer[:, :8], torch.full((1, 8), 2.0)))
        self.assertTrue(torch.equal(longer[:, 8:], torch.zeros(1, 2)))

    def test_resample_and_mel_spectrogram(self):
        processor = AudioProcessor(sample_rate=2000, duration=None, n_mels=4)
        result = self._process(processor, torch.randn(1, 16))

        self.transforms.Resample.assert_called_once_with(4000, 2000)
        kwargs = self.transforms.MelSpectrogram.call_args.kwargs
        self.assertEqual(kwargs["sample_rate"], 2000)
        self.assertEqual(kwargs["n_mels"], 4)
        self.assertEqual(result.shape, (1, 4, 2))

    def test_schema(self):
        waveform, mel = AudioProcessor(), AudioProcessor(n_mels=4)
        self.assertEqual(waveform.schema(), ("value",))
        self.assertFalse(waveform.is_token())
        self.assertEqual((waveform.dim(), mel.dim()), ((2,), (3,)))
        self.assertEqual(waveform.spatial(), (False, True))
        self.assertEqual(mel.spatial(), (False, True, True))

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            AudioProcessor(mean=0.0, std=1.0)
        with self.assertRaises(FileNotFoundError):
            AudioProcessor().process(self.temp_dir / "missing.wav")

    def test_missing_torchaudio(self):
        with mock.patch.dict(sys.modules, {"torchaudio": None}):
            with self.assertRaisesRegex(ImportError, "requires torchaudio"):
                AudioProcessor()


if __name__ == "__main__":
    unittest.main()
