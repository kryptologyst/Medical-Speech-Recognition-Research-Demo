"""Data loading and management utilities for medical speech recognition."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from .preprocessing import AudioPreprocessor, MedicalAudioAugmentation

logger = logging.getLogger(__name__)


class MedicalSpeechDataset(Dataset):
    """Dataset class for medical speech recognition."""

    def __init__(
        self,
        data_path: Union[str, Path],
        metadata_file: Optional[Union[str, Path]] = None,
        preprocessor: Optional[AudioPreprocessor] = None,
        augmentation: Optional[MedicalAudioAugmentation] = None,
        max_duration: float = 30.0,
        include_speakers: bool = False,
    ) -> None:
        """Initialize medical speech dataset.

        Args:
            data_path: Path to audio data directory
            metadata_file: Path to metadata CSV file
            preprocessor: Audio preprocessor instance
            augmentation: Audio augmentation instance
            max_duration: Maximum audio duration in seconds
            include_speakers: Whether to include speaker information
        """
        self.data_path = Path(data_path)
        self.preprocessor = preprocessor or AudioPreprocessor()
        self.augmentation = augmentation
        self.max_duration = max_duration
        self.include_speakers = include_speakers
        
        # Load metadata
        if metadata_file:
            self.metadata = pd.read_csv(metadata_file)
        else:
            self.metadata = self._create_metadata()
        
        # Filter by duration
        self.metadata = self.metadata[
            self.metadata["duration"] <= max_duration
        ].reset_index(drop=True)
        
        logger.info(f"Loaded dataset with {len(self.metadata)} samples")

    def _create_metadata(self) -> pd.DataFrame:
        """Create metadata from directory structure.

        Returns:
            DataFrame with file metadata
        """
        audio_files = []
        
        for ext in ["*.wav", "*.mp3", "*.m4a", "*.flac"]:
            audio_files.extend(self.data_path.glob(f"**/{ext}"))
        
        metadata = []
        for audio_file in audio_files:
            try:
                info = self.preprocessor.get_audio_info(audio_file)
                metadata.append({
                    "file_path": str(audio_file),
                    "filename": audio_file.name,
                    "duration": info["duration"],
                    "sample_rate": info["sample_rate"],
                    "channels": info["channels"],
                    "transcript": "",  # Will be filled from separate files
                })
            except Exception as e:
                logger.warning(f"Could not process {audio_file}: {e}")
        
        return pd.DataFrame(metadata)

    def __len__(self) -> int:
        """Get dataset length."""
        return len(self.metadata)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get dataset item.

        Args:
            idx: Item index

        Returns:
            Dictionary with audio data and metadata
        """
        row = self.metadata.iloc[idx]
        
        # Load audio
        audio_path = row["file_path"]
        audio = self.preprocessor.load_audio(audio_path)
        
        # Apply preprocessing
        audio = self.preprocessor.preprocess_audio(audio)
        
        # Apply augmentation if available
        if self.augmentation and torch.rand(1).item() < 0.5:
            audio = self.augmentation.add_noise(audio, noise_level=0.01)
            audio = self.augmentation.time_shift(audio, shift_ratio=0.1)
        
        # Get transcript
        transcript = row.get("transcript", "")
        
        # Get speaker information if available
        speakers = []
        if self.include_speakers and "speakers" in row:
            try:
                speakers = json.loads(row["speakers"]) if isinstance(row["speakers"], str) else row["speakers"]
            except (json.JSONDecodeError, TypeError):
                speakers = []
        
        return {
            "audio": audio,
            "transcript": transcript,
            "speakers": speakers,
            "file_path": audio_path,
            "duration": row["duration"],
            "sample_rate": row["sample_rate"],
        }

    def get_statistics(self) -> Dict[str, Any]:
        """Get dataset statistics.

        Returns:
            Dictionary with dataset statistics
        """
        stats = {
            "total_samples": len(self.metadata),
            "total_duration": self.metadata["duration"].sum(),
            "mean_duration": self.metadata["duration"].mean(),
            "std_duration": self.metadata["duration"].std(),
            "min_duration": self.metadata["duration"].min(),
            "max_duration": self.metadata["duration"].max(),
            "sample_rates": self.metadata["sample_rate"].value_counts().to_dict(),
            "channels": self.metadata["channels"].value_counts().to_dict(),
        }
        
        return stats


class SyntheticMedicalDataset:
    """Generate synthetic medical speech data for testing."""

    def __init__(
        self,
        output_dir: Union[str, Path],
        sample_rate: int = 16000,
        num_samples: int = 100,
    ) -> None:
        """Initialize synthetic dataset generator.

        Args:
            output_dir: Directory to save synthetic data
            sample_rate: Sample rate for generated audio
            num_samples: Number of samples to generate
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.sample_rate = sample_rate
        self.num_samples = num_samples
        
        # Medical conversation templates
        self.templates = [
            "Patient presents with {symptom}. Vital signs show {vitals}. Recommend {treatment}.",
            "Chief complaint: {complaint}. Physical examination reveals {findings}. Plan: {plan}.",
            "History of {condition}. Current medications include {medications}. Follow up in {timeframe}.",
            "Diagnosis: {diagnosis}. Treatment plan: {treatment}. Patient education: {education}.",
            "Assessment: {assessment}. Recommendations: {recommendations}. Next appointment: {appointment}.",
        ]
        
        # Medical vocabulary
        self.medical_vocab = {
            "symptom": [
                "chest pain", "shortness of breath", "headache", "nausea",
                "fatigue", "dizziness", "abdominal pain", "back pain"
            ],
            "vitals": [
                "blood pressure 120 over 80", "heart rate 72", "temperature 98.6",
                "respiratory rate 16", "oxygen saturation 98 percent"
            ],
            "treatment": [
                "medication", "physical therapy", "diet modification", "lifestyle changes",
                "follow-up appointment", "imaging studies", "laboratory tests"
            ],
            "complaint": [
                "chest discomfort", "difficulty breathing", "severe headache",
                "abdominal cramping", "muscle weakness", "joint pain"
            ],
            "findings": [
                "normal heart sounds", "clear lungs", "no acute distress",
                "mild tenderness", "good range of motion", "stable vital signs"
            ],
            "plan": [
                "continue current medications", "schedule follow-up", "obtain lab work",
                "refer to specialist", "modify treatment", "patient education"
            ],
            "condition": [
                "hypertension", "diabetes", "asthma", "arthritis", "depression",
                "anxiety", "heart disease", "chronic pain"
            ],
            "medications": [
                "lisinopril", "metformin", "albuterol", "ibuprofen", "sertraline",
                "atorvastatin", "warfarin", "prednisone"
            ],
            "timeframe": [
                "one week", "two weeks", "one month", "three months", "six months",
                "one year", "as needed", "immediately"
            ],
            "diagnosis": [
                "acute myocardial infarction", "pneumonia", "migraine", "gastroenteritis",
                "hypertension", "type 2 diabetes", "anxiety disorder", "depression"
            ],
            "assessment": [
                "stable condition", "improving", "worsening", "no change",
                "good response to treatment", "needs adjustment", "requires monitoring"
            ],
            "recommendations": [
                "continue current therapy", "increase medication", "decrease medication",
                "add new medication", "refer to specialist", "schedule follow-up"
            ],
            "education": [
                "medication compliance", "diet and exercise", "symptom monitoring",
                "when to seek help", "lifestyle modifications", "preventive care"
            ],
            "appointment": [
                "next week", "in two weeks", "next month", "in three months",
                "as needed", "urgent follow-up", "routine follow-up"
            ],
        }

    def generate_synthetic_data(self) -> None:
        """Generate synthetic medical speech data."""
        logger.info(f"Generating {self.num_samples} synthetic medical speech samples")
        
        metadata = []
        
        for i in range(self.num_samples):
            # Generate synthetic transcript
            transcript = self._generate_transcript()
            
            # Generate synthetic audio (simple sine wave with noise)
            audio = self._generate_synthetic_audio(len(transcript.split()) * 0.5)
            
            # Save audio file
            audio_filename = f"synthetic_medical_{i:04d}.wav"
            audio_path = self.output_dir / audio_filename
            
            import soundfile as sf
            sf.write(audio_path, audio, self.sample_rate)
            
            # Save transcript
            transcript_filename = f"synthetic_medical_{i:04d}.txt"
            transcript_path = self.output_dir / transcript_filename
            
            with open(transcript_path, "w") as f:
                f.write(transcript)
            
            # Add to metadata
            metadata.append({
                "file_path": str(audio_path),
                "transcript_path": str(transcript_path),
                "transcript": transcript,
                "duration": len(audio) / self.sample_rate,
                "sample_rate": self.sample_rate,
                "channels": 1,
                "synthetic": True,
            })
        
        # Save metadata
        metadata_df = pd.DataFrame(metadata)
        metadata_df.to_csv(self.output_dir / "synthetic_metadata.csv", index=False)
        
        logger.info(f"Synthetic data saved to: {self.output_dir}")

    def _generate_transcript(self) -> str:
        """Generate a synthetic medical transcript.

        Returns:
            Generated transcript string
        """
        import random
        
        template = random.choice(self.templates)
        transcript = template
        
        # Replace placeholders with random medical terms
        for placeholder, terms in self.medical_vocab.items():
            if f"{{{placeholder}}}" in transcript:
                term = random.choice(terms)
                transcript = transcript.replace(f"{{{placeholder}}}", term)
        
        return transcript

    def _generate_synthetic_audio(self, duration: float) -> np.ndarray:
        """Generate synthetic audio waveform.

        Args:
            duration: Duration in seconds

        Returns:
            Synthetic audio waveform
        """
        import numpy as np
        
        # Generate base sine wave
        t = np.linspace(0, duration, int(duration * self.sample_rate))
        frequency = 200 + np.random.uniform(-50, 50)  # Random frequency around 200Hz
        audio = np.sin(2 * np.pi * frequency * t)
        
        # Add noise
        noise = np.random.normal(0, 0.1, len(audio))
        audio = audio + noise
        
        # Add envelope to simulate speech patterns
        envelope = np.exp(-t / duration) * (1 + 0.5 * np.sin(2 * np.pi * 0.5 * t))
        audio = audio * envelope
        
        # Normalize
        audio = audio / np.max(np.abs(audio))
        
        return audio


def create_data_loader(
    dataset: MedicalSpeechDataset,
    batch_size: int = 1,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """Create a data loader for the dataset.

    Args:
        dataset: Medical speech dataset
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes

    Returns:
        DataLoader instance
    """
    def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Custom collate function for variable-length audio."""
        # For now, return batch as-is since we're not doing batch training
        # In a real implementation, you'd pad audio sequences here
        return batch[0] if len(batch) == 1 else batch
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )
