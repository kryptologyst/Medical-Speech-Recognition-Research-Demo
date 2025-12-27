"""Test suite for medical speech recognition."""

import pytest
import torch
import numpy as np
from unittest.mock import Mock, patch

from src.models.asr import MedicalASR, WhisperASR, Wav2Vec2MedicalASR
from src.data.preprocessing import AudioPreprocessor, MedicalAudioAugmentation
from src.metrics.evaluation import MedicalASRMetrics
from src.utils.device import get_device, get_device_info
from src.utils.seeding import set_seed
from src.utils.privacy import MedicalDeIdentifier


class TestMedicalASR:
    """Test cases for MedicalASR class."""

    def test_medical_asr_initialization(self):
        """Test MedicalASR initialization."""
        asr = MedicalASR(
            model_name="whisper-base",
            model_type="whisper",
            medical_vocab=True,
            speaker_diarization=False,
            device="cpu",
            seed=42,
        )
        
        assert asr.model_type == "whisper"
        assert asr.model_name == "whisper-base"
        assert isinstance(asr.asr_model, WhisperASR)

    def test_medical_asr_wav2vec2_initialization(self):
        """Test MedicalASR with Wav2Vec2 initialization."""
        asr = MedicalASR(
            model_name="facebook/wav2vec2-base-960h",
            model_type="wav2vec2",
            device="cpu",
            seed=42,
        )
        
        assert asr.model_type == "wav2vec2"
        assert isinstance(asr.asr_model, Wav2Vec2MedicalASR)

    def test_medical_asr_invalid_model_type(self):
        """Test MedicalASR with invalid model type."""
        with pytest.raises(ValueError):
            MedicalASR(
                model_name="test",
                model_type="invalid",
                device="cpu",
                seed=42,
            )

    def test_get_model_info(self):
        """Test get_model_info method."""
        asr = MedicalASR(
            model_name="whisper-base",
            model_type="whisper",
            device="cpu",
            seed=42,
        )
        
        info = asr.get_model_info()
        assert "model_type" in info
        assert "model_name" in info
        assert "device" in info


class TestAudioPreprocessor:
    """Test cases for AudioPreprocessor class."""

    def test_audio_preprocessor_initialization(self):
        """Test AudioPreprocessor initialization."""
        preprocessor = AudioPreprocessor(
            target_sample_rate=16000,
            normalize=True,
            remove_silence=True,
            noise_reduction=True,
        )
        
        assert preprocessor.target_sample_rate == 16000
        assert preprocessor.normalize is True
        assert preprocessor.remove_silence is True
        assert preprocessor.noise_reduction is True

    def test_normalize_audio(self):
        """Test audio normalization."""
        preprocessor = AudioPreprocessor()
        
        # Test normal audio
        audio = np.array([0.5, -0.3, 0.8, -0.2])
        normalized = preprocessor._normalize_audio(audio)
        assert np.max(np.abs(normalized)) <= 1.0
        
        # Test zero audio
        audio_zero = np.zeros(10)
        normalized_zero = preprocessor._normalize_audio(audio_zero)
        assert np.array_equal(normalized_zero, audio_zero)

    def test_resample_audio(self):
        """Test audio resampling."""
        preprocessor = AudioPreprocessor()
        
        # Create test audio
        duration = 1.0
        orig_sr = 8000
        target_sr = 16000
        
        audio = np.sin(2 * np.pi * 440 * np.linspace(0, duration, int(duration * orig_sr)))
        
        resampled = preprocessor._resample_audio(audio, orig_sr, target_sr)
        
        assert len(resampled) == int(duration * target_sr)
        assert isinstance(resampled, np.ndarray)

    def test_extract_features(self):
        """Test feature extraction."""
        preprocessor = AudioPreprocessor()
        
        # Create test audio
        audio = np.sin(2 * np.pi * 440 * np.linspace(0, 1, 16000))
        
        # Test MFCC extraction
        mfcc = preprocessor.extract_features(audio, feature_type="mfcc")
        assert mfcc.shape[0] == 13  # Default MFCC features
        
        # Test melspectrogram extraction
        mel = preprocessor.extract_features(audio, feature_type="melspectrogram")
        assert len(mel.shape) == 2

    def test_segment_audio(self):
        """Test audio segmentation."""
        preprocessor = AudioPreprocessor()
        
        # Create test audio
        duration = 5.0
        audio = np.sin(2 * np.pi * 440 * np.linspace(0, duration, int(duration * 16000)))
        
        segments = preprocessor.segment_audio(audio, segment_length=2.0, overlap=0.5)
        
        assert len(segments) > 0
        assert all(len(seg) == int(2.0 * 16000) for seg in segments)


class TestMedicalAudioAugmentation:
    """Test cases for MedicalAudioAugmentation class."""

    def test_augmentation_initialization(self):
        """Test MedicalAudioAugmentation initialization."""
        augmentation = MedicalAudioAugmentation(sample_rate=16000)
        assert augmentation.sample_rate == 16000

    def test_add_noise(self):
        """Test noise addition."""
        augmentation = MedicalAudioAugmentation()
        
        audio = np.sin(2 * np.pi * 440 * np.linspace(0, 1, 16000))
        
        # Test Gaussian noise
        noisy_audio = augmentation.add_noise(audio, noise_level=0.01, noise_type="gaussian")
        assert len(noisy_audio) == len(audio)
        assert not np.array_equal(audio, noisy_audio)
        
        # Test uniform noise
        noisy_audio_uniform = augmentation.add_noise(audio, noise_level=0.01, noise_type="uniform")
        assert len(noisy_audio_uniform) == len(audio)

    def test_time_shift(self):
        """Test time shifting."""
        augmentation = MedicalAudioAugmentation()
        
        audio = np.sin(2 * np.pi * 440 * np.linspace(0, 1, 16000))
        
        shifted_audio = augmentation.time_shift(audio, shift_ratio=0.1)
        assert len(shifted_audio) == len(audio)

    def test_speed_change(self):
        """Test speed change."""
        augmentation = MedicalAudioAugmentation()
        
        audio = np.sin(2 * np.pi * 440 * np.linspace(0, 1, 16000))
        
        speed_changed_audio = augmentation.speed_change(audio, speed_factor=1.1)
        assert len(speed_changed_audio) != len(audio)  # Length should change


class TestMedicalASRMetrics:
    """Test cases for MedicalASRMetrics class."""

    def test_metrics_initialization(self):
        """Test MedicalASRMetrics initialization."""
        metrics = MedicalASRMetrics()
        assert isinstance(metrics.medical_terms, dict)
        assert len(metrics.medical_terms) > 0

    def test_compute_wer(self):
        """Test WER computation."""
        metrics = MedicalASRMetrics()
        
        reference = "patient presents with chest pain"
        hypothesis = "patient presents with chest pain"
        
        wer = metrics.compute_wer(reference, hypothesis)
        assert wer == 0.0  # Perfect match
        
        # Test with errors
        hypothesis_error = "patient presents with chest discomfort"
        wer_error = metrics.compute_wer(reference, hypothesis_error)
        assert wer_error > 0.0

    def test_compute_cer(self):
        """Test CER computation."""
        metrics = MedicalASRMetrics()
        
        reference = "chest pain"
        hypothesis = "chest pain"
        
        cer = metrics.compute_cer(reference, hypothesis)
        assert cer == 0.0  # Perfect match

    def test_compute_medical_term_accuracy(self):
        """Test medical term accuracy computation."""
        metrics = MedicalASRMetrics()
        
        reference = "patient has hypertension and chest pain"
        hypothesis = "patient has hypertension and chest pain"
        
        medical_metrics = metrics.compute_medical_term_accuracy([reference], [hypothesis])
        
        assert isinstance(medical_metrics, dict)
        assert "cardiovascular" in medical_metrics

    def test_compute_detailed_metrics(self):
        """Test detailed metrics computation."""
        metrics = MedicalASRMetrics()
        
        reference = "patient presents with chest pain"
        hypothesis = "patient presents with chest pain"
        
        detailed_metrics = metrics.compute_detailed_metrics([reference], [hypothesis])
        
        assert "wer" in detailed_metrics
        assert "cer" in detailed_metrics
        assert "hits" in detailed_metrics
        assert "substitutions" in detailed_metrics
        assert "deletions" in detailed_metrics
        assert "insertions" in detailed_metrics


class TestDeviceUtils:
    """Test cases for device utilities."""

    def test_get_device(self):
        """Test device detection."""
        device = get_device()
        assert device in ["cuda", "mps", "cpu"]

    def test_get_device_info(self):
        """Test device information."""
        device_info = get_device_info()
        
        assert "cuda_available" in device_info
        assert "mps_available" in device_info
        assert "current_device" in device_info
        assert isinstance(device_info["cuda_available"], bool)
        assert isinstance(device_info["mps_available"], bool)

    def test_set_seed(self):
        """Test seed setting."""
        # This is hard to test directly, but we can ensure it doesn't raise errors
        set_seed(42)
        assert True  # If no exception is raised, test passes


class TestMedicalDeIdentifier:
    """Test cases for MedicalDeIdentifier class."""

    def test_deidentifier_initialization(self):
        """Test MedicalDeIdentifier initialization."""
        deidentifier = MedicalDeIdentifier(use_presidio=False)
        assert isinstance(deidentifier.medical_patterns, dict)
        assert len(deidentifier.medical_patterns) > 0

    def test_check_phi_content(self):
        """Test PHI content detection."""
        deidentifier = MedicalDeIdentifier(use_presidio=False)
        
        # Test text with PHI
        text_with_phi = "Patient ID: 12345, MRN: 67890"
        phi_check = deidentifier.check_phi_content(text_with_phi)
        
        assert phi_check["phi_detected"] is True
        assert len(phi_check["phi_types"]) > 0
        assert phi_check["risk_level"] in ["HIGH", "MEDIUM", "LOW", "NONE"]
        
        # Test text without PHI
        text_without_phi = "Patient presents with chest pain"
        phi_check_clean = deidentifier.check_phi_content(text_without_phi)
        
        assert phi_check_clean["phi_detected"] is False
        assert len(phi_check_clean["phi_types"]) == 0

    def test_deidentify_text(self):
        """Test text de-identification."""
        deidentifier = MedicalDeIdentifier(use_presidio=False)
        
        text = "Patient ID: 12345 has chest pain"
        result = deidentifier.deidentify_text(text)
        
        assert "original_text" in result
        assert "deidentified_text" in result
        assert "identified_entities" in result
        assert "deidentification_applied" in result
        assert result["original_text"] == text
        assert "[PATIENT_ID]" in result["deidentified_text"]


class TestIntegration:
    """Integration tests."""

    def test_end_to_end_pipeline(self):
        """Test end-to-end pipeline with synthetic data."""
        # Create synthetic audio
        duration = 2.0
        sample_rate = 16000
        audio = np.sin(2 * np.pi * 440 * np.linspace(0, duration, int(duration * sample_rate)))
        
        # Test preprocessing
        preprocessor = AudioPreprocessor()
        processed_audio = preprocessor.preprocess_audio(audio)
        
        assert len(processed_audio) > 0
        assert isinstance(processed_audio, np.ndarray)
        
        # Test augmentation
        augmentation = MedicalAudioAugmentation()
        augmented_audio = augmentation.add_noise(processed_audio, noise_level=0.01)
        
        assert len(augmented_audio) == len(processed_audio)
        
        # Test metrics
        metrics = MedicalASRMetrics()
        reference = "patient has chest pain"
        hypothesis = "patient has chest pain"
        
        wer = metrics.compute_wer(reference, hypothesis)
        assert wer == 0.0

    @patch('whisper.load_model')
    def test_whisper_asr_mock(self, mock_load_model):
        """Test WhisperASR with mocked Whisper."""
        # Mock the Whisper model
        mock_model = Mock()
        mock_model.transcribe.return_value = {
            "text": "patient has chest pain",
            "language": "en",
            "segments": [{"start": 0, "end": 2, "avg_logprob": -0.5}],
        }
        mock_load_model.return_value = mock_model
        
        # Test WhisperASR
        asr = WhisperASR(model_name="base", device="cpu", seed=42)
        
        # Create test audio
        audio = np.sin(2 * np.pi * 440 * np.linspace(0, 1, 16000))
        
        result = asr.transcribe(audio)
        
        assert result["text"] == "patient has chest pain"
        assert result["language"] == "en"
        assert "confidence" in result


if __name__ == "__main__":
    pytest.main([__file__])
