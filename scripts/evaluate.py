#!/usr/bin/env python3
"""Evaluation script for medical speech recognition models."""

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import torch
import yaml

from src.models.asr import MedicalASR
from src.data.dataset import MedicalSpeechDataset
from src.data.preprocessing import AudioPreprocessor
from src.metrics.evaluation import MedicalASRMetrics
from src.utils.device import get_device_info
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


def load_model(model_path: str, config: Dict[str, Any]) -> MedicalASR:
    """Load trained model.

    Args:
        model_path: Path to model directory
        config: Configuration dictionary

    Returns:
        Loaded model
    """
    model_config = config["model"]
    
    # Load model info
    model_info_path = Path(model_path) / "model_info.json"
    if model_info_path.exists():
        with open(model_info_path, "r") as f:
            model_info = json.load(f)
        logger.info(f"Loaded model info: {model_info}")
    
    # Initialize model
    model = MedicalASR(
        model_name=model_config["name"],
        model_type=model_config["type"],
        medical_vocab=model_config.get("medical_vocab", True),
        speaker_diarization=model_config.get("speaker_diarization", False),
        device=model_config.get("device", "auto"),
        seed=42,
    )
    
    logger.info(f"Loaded {model_config['type']} model: {model_config['name']}")
    
    return model


def evaluate_on_dataset(
    model: MedicalASR,
    dataset: Any,
    config: Dict[str, Any],
    max_samples: int = 50,
) -> Dict[str, Any]:
    """Evaluate model on dataset.

    Args:
        model: Trained model
        dataset: Test dataset
        config: Configuration dictionary
        max_samples: Maximum number of samples to evaluate

    Returns:
        Evaluation results
    """
    logger.info(f"Evaluating on {min(len(dataset), max_samples)} samples...")
    
    # Initialize metrics
    metrics_calculator = MedicalASRMetrics()
    
    # Collect predictions
    references = []
    predictions = []
    reference_speakers = []
    
    for i, sample in enumerate(dataset):
        if i >= max_samples:
            break
            
        try:
            # Get prediction
            result = model.transcribe(sample["audio"])
            
            references.append(sample["transcript"])
            predictions.append(result)
            
            if sample["speakers"]:
                reference_speakers.append(sample["speakers"])
                
        except Exception as e:
            logger.warning(f"Failed to process sample {i}: {e}")
            continue
    
    # Compute comprehensive metrics
    evaluation_results = metrics_calculator.compute_comprehensive_metrics(
        references=references,
        predictions=predictions,
        reference_speakers=reference_speakers if reference_speakers else None,
    )
    
    return evaluation_results


def generate_detailed_report(
    evaluation_results: Dict[str, Any],
    output_path: str,
) -> None:
    """Generate detailed evaluation report.

    Args:
        evaluation_results: Evaluation results
        output_path: Path to save report
    """
    metrics_calculator = MedicalASRMetrics()
    
    # Generate text report
    report = metrics_calculator.generate_evaluation_report(
        evaluation_results,
        output_path=output_path,
    )
    
    # Generate JSON report
    json_path = output_path.replace(".txt", ".json")
    with open(json_path, "w") as f:
        json.dump(evaluation_results, f, indent=2, default=str)
    
    logger.info(f"Detailed report saved to: {output_path}")
    logger.info(f"JSON results saved to: {json_path}")


def create_leaderboard(
    results: List[Dict[str, Any]],
    output_path: str,
) -> None:
    """Create evaluation leaderboard.

    Args:
        results: List of evaluation results
        output_path: Path to save leaderboard
    """
    leaderboard_lines = [
        "=" * 80,
        "MEDICAL SPEECH RECOGNITION LEADERBOARD",
        "=" * 80,
        "",
        f"{'Model':<20} {'WER':<8} {'CER':<8} {'Medical F1':<12} {'Calibration':<12}",
        "-" * 80,
    ]
    
    # Sort by WER (lower is better)
    sorted_results = sorted(results, key=lambda x: x["basic_metrics"]["wer"])
    
    for i, result in enumerate(sorted_results):
        model_name = result.get("model_name", f"Model_{i+1}")
        wer = result["basic_metrics"]["wer"]
        cer = result["basic_metrics"]["cer"]
        
        # Calculate average medical F1
        medical_metrics = result["medical_metrics"]
        avg_medical_f1 = sum(
            cat_metrics["f1"] for cat_metrics in medical_metrics.values()
        ) / len(medical_metrics) if medical_metrics else 0.0
        
        # Get calibration error
        ece = result["calibration_metrics"]["ece"]
        
        leaderboard_lines.append(
            f"{model_name:<20} {wer:<8.4f} {cer:<8.4f} {avg_medical_f1:<12.4f} {ece:<12.4f}"
        )
    
    leaderboard_lines.extend([
        "",
        "=" * 80,
        "END OF LEADERBOARD",
        "=" * 80,
    ])
    
    leaderboard = "\n".join(leaderboard_lines)
    
    with open(output_path, "w") as f:
        f.write(leaderboard)
    
    logger.info(f"Leaderboard saved to: {output_path}")


def main() -> None:
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate medical speech recognition model")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to trained model directory",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/whisper_medical.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="data/processed",
        help="Path to test data",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results",
        help="Output directory for results",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=50,
        help="Maximum number of samples to evaluate",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    
    args = parser.parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Load configuration
    config = load_config(args.config)
    logger.info(f"Loaded configuration from: {args.config}")
    
    # Print device information
    device_info = get_device_info()
    logger.info(f"Device information: {device_info}")
    
    # Load model
    model = load_model(args.model_path, config)
    
    # Set up test data
    data_config = config["data"]
    preprocessor = AudioPreprocessor(
        target_sample_rate=data_config["sample_rate"],
        normalize=data_config["normalize"],
        remove_silence=data_config["remove_silence"],
        noise_reduction=data_config["noise_reduction"],
    )
    
    test_dataset = MedicalSpeechDataset(
        data_path=args.data_path,
        preprocessor=preprocessor,
        max_duration=data_config["max_duration"],
        include_speakers=config["model"].get("speaker_diarization", False),
    )
    
    # Evaluate model
    evaluation_results = evaluate_on_dataset(
        model, test_dataset, config, args.max_samples
    )
    
    # Add model name to results
    evaluation_results["model_name"] = config["model"]["name"]
    
    # Generate detailed report
    report_path = Path(args.output_dir) / "evaluation_report.txt"
    generate_detailed_report(evaluation_results, str(report_path))
    
    # Create leaderboard (for single model)
    leaderboard_path = Path(args.output_dir) / "leaderboard.txt"
    create_leaderboard([evaluation_results], str(leaderboard_path))
    
    # Print summary
    logger.info("Evaluation Summary:")
    logger.info(f"  WER: {evaluation_results['basic_metrics']['wer']:.4f}")
    logger.info(f"  CER: {evaluation_results['basic_metrics']['cer']:.4f}")
    logger.info(f"  Calibration ECE: {evaluation_results['calibration_metrics']['ece']:.4f}")
    
    logger.info(f"Evaluation completed. Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
