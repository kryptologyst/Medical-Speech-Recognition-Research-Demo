"""Audio preprocessing utilities for medical speech recognition."""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio
from scipy import signal

logger = logging.getLogger(__name__)


class AudioPreprocessor:
    """Audio preprocessing utilities for medical speech recognition."""

    def __init__(
        self,
        target_sample_rate: int = 16000,
        normalize: bool = True,
        remove_silence: bool = True,
        noise_reduction: bool = True,
    ) -> None:
        """Initialize audio preprocessor.

        Args:
            target_sample_rate: Target sample rate for audio
            normalize: Whether to normalize audio amplitude
            remove_silence: Whether to remove silence from audio
            noise_reduction: Whether to apply noise reduction
        """
        self.target_sample_rate = target_sample_rate
        self.normalize = normalize
        self.remove_silence = remove_silence
        self.noise_reduction = noise_reduction

    def load_audio(
        self,
        audio_path: Union[str, Path],
        **kwargs: Dict[str, any],
    ) -> np.ndarray:
        """Load audio file and return waveform.

        Args:
            audio_path: Path to audio file
            **kwargs: Additional parameters for librosa.load

        Returns:
            Audio waveform as numpy array
        """
        try:
            # Load audio with librosa for better format support
            waveform, sr = librosa.load(
                str(audio_path),
                sr=self.target_sample_rate,
                mono=True,
                **kwargs,
            )
            
            logger.info(f"Loaded audio: {audio_path}, shape: {waveform.shape}, sr: {sr}")
            return waveform
            
        except Exception as e:
            logger.error(f"Failed to load audio {audio_path}: {e}")
            raise

    def preprocess_audio(
        self,
        audio: np.ndarray,
        sample_rate: Optional[int] = None,
    ) -> np.ndarray:
        """Apply preprocessing to audio waveform.

        Args:
            audio: Input audio waveform
            sample_rate: Original sample rate (if different from target)

        Returns:
            Preprocessed audio waveform
        """
        processed_audio = audio.copy()

        # Resample if necessary
        if sample_rate and sample_rate != self.target_sample_rate:
            processed_audio = self._resample_audio(
                processed_audio, sample_rate, self.target_sample_rate
            )

        # Apply noise reduction
        if self.noise_reduction:
            processed_audio = self._reduce_noise(processed_audio)

        # Remove silence
        if self.remove_silence:
            processed_audio = self._remove_silence(processed_audio)

        # Normalize amplitude
        if self.normalize:
            processed_audio = self._normalize_audio(processed_audio)

        return processed_audio

    def _resample_audio(
        self,
        audio: np.ndarray,
        orig_sr: int,
        target_sr: int,
    ) -> np.ndarray:
        """Resample audio to target sample rate.

        Args:
            audio: Input audio waveform
            orig_sr: Original sample rate
            target_sr: Target sample rate

        Returns:
            Resampled audio waveform
        """
        return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)

    def _reduce_noise(self, audio: np.ndarray) -> np.ndarray:
        """Apply basic noise reduction using spectral gating.

        Args:
            audio: Input audio waveform

        Returns:
            Noise-reduced audio waveform
        """
        # Simple spectral gating noise reduction
        stft = librosa.stft(audio)
        magnitude = np.abs(stft)
        phase = np.angle(stft)

        # Estimate noise floor
        noise_floor = np.percentile(magnitude, 10, axis=1, keepdims=True)
        
        # Apply spectral gating
        mask = magnitude > (noise_floor * 2)
        cleaned_stft = mask * magnitude * np.exp(1j * phase)
        
        # Convert back to time domain
        cleaned_audio = librosa.istft(cleaned_stft)
        
        return cleaned_audio

    def _remove_silence(
        self,
        audio: np.ndarray,
        threshold: float = 0.01,
        min_silence_duration: float = 0.1,
    ) -> np.ndarray:
        """Remove silence from audio.

        Args:
            audio: Input audio waveform
            threshold: Silence threshold
            min_silence_duration: Minimum duration of silence to remove

        Returns:
            Audio with silence removed
        """
        # Find non-silent regions
        non_silent = np.abs(audio) > threshold
        
        # Find silence regions longer than minimum duration
        min_samples = int(min_silence_duration * self.target_sample_rate)
        
        # Use scipy to find regions
        regions = signal.find_peaks(
            non_silent.astype(int),
            height=0.5,
            distance=min_samples,
        )[0]
        
        if len(regions) == 0:
            return audio
        
        # Keep only non-silent regions
        start_idx = max(0, regions[0] - min_samples // 2)
        end_idx = min(len(audio), regions[-1] + min_samples // 2)
        
        return audio[start_idx:end_idx]

    def _normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """Normalize audio amplitude.

        Args:
            audio: Input audio waveform

        Returns:
            Normalized audio waveform
        """
        # Avoid division by zero
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            return audio / max_val
        return audio

    def extract_features(
        self,
        audio: np.ndarray,
        feature_type: str = "mfcc",
        **kwargs: Dict[str, any],
    ) -> np.ndarray:
        """Extract audio features.

        Args:
            audio: Input audio waveform
            feature_type: Type of features to extract
            **kwargs: Additional parameters for feature extraction

        Returns:
            Extracted features
        """
        if feature_type.lower() == "mfcc":
            return librosa.feature.mfcc(
                y=audio,
                sr=self.target_sample_rate,
                **kwargs,
            )
        elif feature_type.lower() == "melspectrogram":
            return librosa.feature.melspectrogram(
                y=audio,
                sr=self.target_sample_rate,
                **kwargs,
            )
        elif feature_type.lower() == "spectral_centroid":
            return librosa.feature.spectral_centroid(
                y=audio,
                sr=self.target_sample_rate,
                **kwargs,
            )
        else:
            raise ValueError(f"Unsupported feature type: {feature_type}")

    def segment_audio(
        self,
        audio: np.ndarray,
        segment_length: float = 10.0,
        overlap: float = 0.5,
    ) -> List[np.ndarray]:
        """Segment audio into overlapping chunks.

        Args:
            audio: Input audio waveform
            segment_length: Length of each segment in seconds
            overlap: Overlap ratio between segments

        Returns:
            List of audio segments
        """
        segment_samples = int(segment_length * self.target_sample_rate)
        hop_samples = int(segment_samples * (1 - overlap))
        
        segments = []
        for start in range(0, len(audio) - segment_samples + 1, hop_samples):
            end = start + segment_samples
            segments.append(audio[start:end])
        
        return segments

    def get_audio_info(self, audio_path: Union[str, Path]) -> Dict[str, any]:
        """Get information about audio file.

        Args:
            audio_path: Path to audio file

        Returns:
            Dictionary with audio information
        """
        try:
            info = sf.info(str(audio_path))
            return {
                "duration": info.duration,
                "sample_rate": info.samplerate,
                "channels": info.channels,
                "format": info.format,
                "subtype": info.subtype,
                "frames": info.frames,
            }
        except Exception as e:
            logger.error(f"Failed to get audio info for {audio_path}: {e}")
            raise


class MedicalAudioAugmentation:
    """Audio augmentation techniques for medical speech data."""

    def __init__(self, sample_rate: int = 16000) -> None:
        """Initialize audio augmentation.

        Args:
            sample_rate: Sample rate of audio
        """
        self.sample_rate = sample_rate

    def add_noise(
        self,
        audio: np.ndarray,
        noise_level: float = 0.01,
        noise_type: str = "gaussian",
    ) -> np.ndarray:
        """Add noise to audio.

        Args:
            audio: Input audio waveform
            noise_level: Level of noise to add
            noise_type: Type of noise ("gaussian", "uniform")

        Returns:
            Audio with added noise
        """
        if noise_type == "gaussian":
            noise = np.random.normal(0, noise_level, len(audio))
        elif noise_type == "uniform":
            noise = np.random.uniform(-noise_level, noise_level, len(audio))
        else:
            raise ValueError(f"Unsupported noise type: {noise_type}")
        
        return audio + noise

    def time_shift(
        self,
        audio: np.ndarray,
        shift_ratio: float = 0.1,
    ) -> np.ndarray:
        """Apply time shifting to audio.

        Args:
            audio: Input audio waveform
            shift_ratio: Ratio of audio length to shift

        Returns:
            Time-shifted audio
        """
        shift_samples = int(len(audio) * shift_ratio)
        shift_samples = np.random.randint(-shift_samples, shift_samples)
        
        if shift_samples > 0:
            return np.pad(audio[shift_samples:], (shift_samples, 0), mode="constant")
        elif shift_samples < 0:
            return np.pad(audio[:shift_samples], (0, -shift_samples), mode="constant")
        else:
            return audio

    def pitch_shift(
        self,
        audio: np.ndarray,
        n_steps: float = 2.0,
    ) -> np.ndarray:
        """Apply pitch shifting to audio.

        Args:
            audio: Input audio waveform
            n_steps: Number of semitones to shift

        Returns:
            Pitch-shifted audio
        """
        return librosa.effects.pitch_shift(
            audio,
            sr=self.sample_rate,
            n_steps=n_steps,
        )

    def speed_change(
        self,
        audio: np.ndarray,
        speed_factor: float = 1.1,
    ) -> np.ndarray:
        """Apply speed change to audio.

        Args:
            audio: Input audio waveform
            speed_factor: Speed change factor

        Returns:
            Speed-changed audio
        """
        return librosa.effects.time_stretch(audio, rate=speed_factor)
