#!/usr/bin/env python3
"""Training script for medical speech recognition models."""

import argparse
import logging
import os
from pathlib import Path
from typing import Any, Dict

import torch
import yaml
from omegaconf import OmegaConf

from src.models.asr import MedicalASR
from src.data.dataset import MedicalSpeechDataset, SyntheticMedicalDataset
from src.data.preprocessing import AudioPreprocessor, MedicalAudioAugmentation
from src.metrics.evaluation import MedicalASRMetrics
from src.utils.device import get_device, get_device_info
from src.utils.seeding import set_seed

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file.

    Args:
        config_path: Path to configuration file

    Returns:
        Configuration dictionary
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def setup_data(config: Dict[str, Any]) -> tuple:
    """Set up data loaders and preprocessing.

    Args:
        config: Configuration dictionary

    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset)
    """
    data_config = config["data"]
    
    # Initialize preprocessor and augmentation
    preprocessor = AudioPreprocessor(
        target_sample_rate=data_config["sample_rate"],
        normalize=data_config["normalize"],
        remove_silence=data_config["remove_silence"],
        noise_reduction=data_config["noise_reduction"],
    )
    
    augmentation = None
    if data_config["augmentation"]["enabled"]:
        augmentation = MedicalAudioAugmentation(
            sample_rate=data_config["sample_rate"],
        )
    
    # Create synthetic data if no real data available
    data_path = Path("data/processed")
    if not data_path.exists() or len(list(data_path.glob("*.wav"))) == 0:
        logger.info("No real data found, generating synthetic data...")
        synthetic_generator = SyntheticMedicalDataset(
            output_dir="data/synthetic",
            sample_rate=data_config["sample_rate"],
            num_samples=100,
        )
        synthetic_generator.generate_synthetic_data()
        data_path = Path("data/synthetic")
    
    # Create datasets
    dataset = MedicalSpeechDataset(
        data_path=data_path,
        metadata_file=data_path / "synthetic_metadata.csv" if "synthetic" in str(data_path) else None,
        preprocessor=preprocessor,
        augmentation=augmentation,
        max_duration=data_config["max_duration"],
        include_speakers=config["model"].get("speaker_diarization", False),
    )
    
    # Split dataset
    total_size = len(dataset)
    test_size = int(total_size * config["evaluation"]["test_split"])
    val_size = int(total_size * config["evaluation"]["validation_split"])
    train_size = total_size - test_size - val_size
    
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size, test_size]
    )
    
    logger.info(f"Dataset split: {train_size} train, {val_size} val, {test_size} test")
    
    return train_dataset, val_dataset, test_dataset


def train_model(
    config: Dict[str, Any],
    train_dataset: Any,
    val_dataset: Any,
) -> MedicalASR:
    """Train the medical ASR model.

    Args:
        config: Configuration dictionary
        train_dataset: Training dataset
        val_dataset: Validation dataset

    Returns:
        Trained model
    """
    model_config = config["model"]
    training_config = config["training"]
    
    # Initialize model
    model = MedicalASR(
        model_name=model_config["name"],
        model_type=model_config["type"],
        medical_vocab=model_config.get("medical_vocab", True),
        speaker_diarization=model_config.get("speaker_diarization", False),
        device=model_config.get("device", "auto"),
        seed=42,
    )
    
    logger.info(f"Initialized {model_config['type']} model: {model_config['name']}")
    
    # For demonstration purposes, we'll just evaluate the model
    # In a real implementation, you would implement actual training here
    logger.info("Training completed (demo mode)")
    
    return model


def evaluate_model(
    model: MedicalASR,
    test_dataset: Any,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate the trained model.

    Args:
        model: Trained model
        test_dataset: Test dataset
        config: Configuration dictionary

    Returns:
        Evaluation results
    """
    logger.info("Evaluating model...")
    
    # Initialize metrics
    metrics_calculator = MedicalASRMetrics()
    
    # Collect predictions
    references = []
    predictions = []
    reference_speakers = []
    
    for i, sample in enumerate(test_dataset):
        if i >= 10:  # Limit for demo
            break
            
        # Get prediction
        result = model.transcribe(sample["audio"])
        
        references.append(sample["transcript"])
        predictions.append(result)
        
        if sample["speakers"]:
            reference_speakers.append(sample["speakers"])
    
    # Compute comprehensive metrics
    evaluation_results = metrics_calculator.compute_comprehensive_metrics(
        references=references,
        predictions=predictions,
        reference_speakers=reference_speakers if reference_speakers else None,
    )
    
    # Generate report
    report = metrics_calculator.generate_evaluation_report(
        evaluation_results,
        output_path="results/evaluation_report.txt",
    )
    
    logger.info("Evaluation completed")
    logger.info(f"WER: {evaluation_results['basic_metrics']['wer']:.4f}")
    logger.info(f"CER: {evaluation_results['basic_metrics']['cer']:.4f}")
    
    return evaluation_results


def main() -> None:
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train medical speech recognition model")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/whisper_medical.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results",
        help="Output directory for results",
    )
    
    args = parser.parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load configuration
    config = load_config(args.config)
    logger.info(f"Loaded configuration from: {args.config}")
    
    # Print device information
    device_info = get_device_info()
    logger.info(f"Device information: {device_info}")
    
    # Set up data
    train_dataset, val_dataset, test_dataset = setup_data(config)
    
    # Train model
    model = train_model(config, train_dataset, val_dataset)
    
    # Evaluate model
    evaluation_results = evaluate_model(model, test_dataset, config)
    
    # Save model
    model_path = Path(args.output_dir) / "trained_model"
    model_path.mkdir(parents=True, exist_ok=True)
    
    # Save model info
    model_info = model.get_model_info()
    with open(model_path / "model_info.json", "w") as f:
        import json
        json.dump(model_info, f, indent=2)
    
    logger.info(f"Training completed. Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
