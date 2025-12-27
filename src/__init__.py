"""Medical Speech Recognition Package."""

__version__ = "1.0.0"
__author__ = "Medical AI Research Team"
__description__ = "Medical Speech Recognition for Research and Education"

from .models.asr import MedicalASR, WhisperASR, Wav2Vec2MedicalASR
from .data.preprocessing import AudioPreprocessor, MedicalAudioAugmentation
from .data.dataset import MedicalSpeechDataset, SyntheticMedicalDataset
from .metrics.evaluation import MedicalASRMetrics
from .utils.device import get_device, get_device_info
from .utils.seeding import set_seed
from .utils.privacy import MedicalDeIdentifier, PrivacyCompliance

__all__ = [
    "MedicalASR",
    "WhisperASR", 
    "Wav2Vec2MedicalASR",
    "AudioPreprocessor",
    "MedicalAudioAugmentation",
    "MedicalSpeechDataset",
    "SyntheticMedicalDataset",
    "MedicalASRMetrics",
    "get_device",
    "get_device_info",
    "set_seed",
    "MedicalDeIdentifier",
    "PrivacyCompliance",
]
