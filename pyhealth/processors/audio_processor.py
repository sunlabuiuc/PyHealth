from pathlib import Path
from typing import Any, List, Optional, Union
import torch

from . import register_processor
from .base_processor import LegacyFeatureProcessor


@register_processor("audio")
class AudioProcessor(LegacyFeatureProcessor):
    """Feature processor for loading audio from disk and converting them to tensors.

    Args:
        sample_rate: Desired output sample rate. If None, keeps original sample rate.
            Defaults to 4000.
        duration: Desired duration in seconds. If None, keeps original duration.
            If shorter than audio, truncates. If longer, pads with zeros.
            Defaults to 20.0.
        to_mono: Whether to convert stereo audio to mono. Defaults to True.
        normalize: Whether to subtract the mean and divide by the standard
            deviation. Defaults to False.
        mean: Precomputed mean for normalization. If None, each recording's own
            mean is used. Defaults to None.
        std: Precomputed std for normalization. If None, each recording's own
            standard deviation is used. A recording with no spread, such as a
            silent one, is only centered. Defaults to None.
        n_mels: Number of mel filterbanks. If provided, converts to mel spectrogram.
            Defaults to None (keeps waveform).
        n_fft: Size of FFT for spectrogram. Defaults to 400.
        hop_length: Length of hop between STFT windows. Defaults to None.

    Raises:
        ValueError: If normalization parameters are inconsistent.

    Examples:
        >>> from pyhealth.processors import AudioProcessor
        >>> p = AudioProcessor(sample_rate=16000, duration=5.0)  # doctest: +SKIP
        >>> p.process("recording.wav").shape  # doctest: +SKIP
        torch.Size([1, 80000])
    """

    stores_tensor = True

    def __init__(
        self,
        sample_rate: Optional[int] = 4000,  # BMD-HS original sample rate
        duration: Optional[float] = 20.0,  # maximum duration of recordings in BMD-HS
        to_mono: bool = True,
        normalize: bool = False,
        mean: Optional[float] = None,
        std: Optional[float] = None,
        n_mels: Optional[int] = None,
        n_fft: int = 400,
        hop_length: Optional[int] = None,
    ) -> None:
        try:
            import torchaudio
        except ImportError:
            raise ImportError(
                "AudioProcessor requires torchaudio. "
                "Install it with: pip install torchaudio"
            )

        self.sample_rate = sample_rate
        self.duration = duration
        self.to_mono = to_mono
        self.normalize = normalize
        self.mean = mean
        self.std = std
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length

        if not self.normalize and (self.mean is not None or self.std is not None):
            raise ValueError(
                "Mean and std are provided but normalize is set to False. "
                "Either provide normalize=True, or remove mean and std."
            )

    def process(self, value: Union[str, Path]) -> Any:
        """Process a single audio path into a transformed tensor.

        Args:
            value: Path to audio file as string or Path object.

        Returns:
            Transformed audio tensor. Shape depends on parameters:
            - Waveform: (channels, samples)
            - Mel spectrogram: (channels, n_mels, time)

        Raises:
            FileNotFoundError: If the audio file does not exist.
        """
        import torchaudio
        import torchaudio.transforms as T

        audio_path = Path(value)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # Load audio
        waveform, orig_sample_rate = torchaudio.load(audio_path)

        # Resample if needed
        if self.sample_rate is not None and orig_sample_rate != self.sample_rate:
            resampler = T.Resample(orig_sample_rate, self.sample_rate)
            waveform = resampler(waveform)
            current_sample_rate = self.sample_rate
        else:
            current_sample_rate = orig_sample_rate

        # Convert to mono if needed
        if self.to_mono and waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        # Adjust duration if specified
        if self.duration is not None:
            target_length = int(self.duration * current_sample_rate)
            current_length = waveform.shape[1]

            if current_length > target_length:
                # Truncate
                waveform = waveform[:, :target_length]
            elif current_length < target_length:
                # Pad with zeros
                padding = target_length - current_length
                waveform = torch.nn.functional.pad(waveform, (0, padding))

        # Convert to mel spectrogram if specified
        if self.n_mels is not None:
            mel_transform = T.MelSpectrogram(
                sample_rate=current_sample_rate,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                n_mels=self.n_mels,
            )
            waveform = mel_transform(waveform)

        # Normalize if specified
        if self.normalize:
            # Computed per recording. Storing them would apply the statistics
            # of the first recording to all others.
            mean = waveform.mean() if self.mean is None else self.mean
            std = waveform.std() if self.std is None else self.std
            # A constant recording has no spread to scale by, only rounding error.
            if self.std is None and not std > 1e-6 * waveform.mean().abs():
                std = 1.0
            waveform = (waveform - mean) / std

        return waveform

    def is_token(self) -> bool:
        """Audio data is continuous (float-valued), not discrete tokens.

        Returns:
            False, since audio waveforms and spectrograms are continuous signals.
        """
        return False

    def schema(self) -> tuple[str, ...]:
        """Returns the schema of the processed audio feature.

        The audio processor emits a single tensor (waveform or mel spectrogram).

        Returns:
            ("value",)
        """
        return ("value",)

    def dim(self) -> tuple[int, ...]:
        """Number of dimensions for the output tensor.

        Returns:
            (2,) for waveform output (channels, samples), or
            (3,) for mel spectrogram output (channels, n_mels, time).
        """
        if self.n_mels is not None:
            return (3,)
        return (2,)

    def spatial(self) -> tuple[bool, ...]:
        """Whether each dimension of the output tensor is spatial.

        For waveform (channels, samples): channels is not spatial, samples is.
        For mel spectrogram (channels, n_mels, time): channels is not spatial,
        n_mels and time are.

        Returns:
            Tuple of booleans for each axis.
        """
        if self.n_mels is not None:
            # (channels, n_mels, time)
            return (False, True, True)
        # (channels, samples)
        return (False, True)

    def __repr__(self) -> str:
        return (
            f"AudioProcessor(sample_rate={self.sample_rate}, "
            f"duration={self.duration}, to_mono={self.to_mono}, "
            f"normalize={self.normalize}, mean={self.mean}, std={self.std}, "
            f"n_mels={self.n_mels}, n_fft={self.n_fft}, "
            f"hop_length={self.hop_length})"
        )
