"""Setup script for medical models and dependencies."""

import logging
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


def install_presidio_models():
    """Install Presidio models for de-identification."""
    try:
        logger.info("Installing Presidio models...")
        subprocess.run([
            sys.executable, "-m", "spacy", "download", "en_core_web_sm"
        ], check=True)
        logger.info("Presidio models installed successfully")
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to install Presidio models: {e}")


def download_whisper_models():
    """Download Whisper models."""
    try:
        logger.info("Downloading Whisper models...")
        import whisper
        
        # Download base model
        whisper.load_model("base")
        logger.info("Whisper base model downloaded")
        
        # Download small model
        whisper.load_model("small")
        logger.info("Whisper small model downloaded")
        
    except Exception as e:
        logger.error(f"Failed to download Whisper models: {e}")


def setup_medical_vocabulary():
    """Set up medical vocabulary files."""
    try:
        logger.info("Setting up medical vocabulary...")
        
        # Create vocabulary directory
        vocab_dir = Path("data/vocabulary")
        vocab_dir.mkdir(parents=True, exist_ok=True)
        
        # Medical terminology by category
        medical_vocab = {
            "cardiovascular": [
                "myocardial infarction", "hypertension", "hypotension",
                "tachycardia", "bradycardia", "arrhythmia", "angina",
                "atherosclerosis", "cardiomyopathy", "endocarditis"
            ],
            "respiratory": [
                "pneumonia", "asthma", "bronchitis", "emphysema",
                "dyspnea", "tachypnea", "hypoxia", "respiratory failure",
                "pneumothorax", "pleural effusion"
            ],
            "neurological": [
                "stroke", "seizure", "migraine", "epilepsy",
                "dementia", "alzheimer", "parkinson", "multiple sclerosis",
                "neuropathy", "encephalitis"
            ],
            "gastrointestinal": [
                "gastritis", "ulcer", "hepatitis", "cirrhosis",
                "pancreatitis", "cholecystitis", "appendicitis",
                "colitis", "diverticulitis", "hernia"
            ],
            "medications": [
                "acetaminophen", "ibuprofen", "aspirin", "morphine",
                "insulin", "metformin", "lisinopril", "atorvastatin",
                "warfarin", "prednisone"
            ]
        }
        
        # Save vocabulary files
        import json
        for category, terms in medical_vocab.items():
            vocab_file = vocab_dir / f"{category}.json"
            with open(vocab_file, "w") as f:
                json.dump(terms, f, indent=2)
        
        logger.info(f"Medical vocabulary saved to: {vocab_dir}")
        
    except Exception as e:
        logger.error(f"Failed to setup medical vocabulary: {e}")


def create_directories():
    """Create necessary directories."""
    directories = [
        "data/raw",
        "data/processed",
        "data/transcripts",
        "data/synthetic",
        "data/vocabulary",
        "models",
        "checkpoints",
        "results",
        "logs",
        "assets",
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {directory}")


def main():
    """Main setup function."""
    logging.basicConfig(level=logging.INFO)
    
    logger.info("Setting up Medical Speech Recognition project...")
    
    # Create directories
    create_directories()
    
    # Install Presidio models
    install_presidio_models()
    
    # Download Whisper models
    download_whisper_models()
    
    # Setup medical vocabulary
    setup_medical_vocabulary()
    
    logger.info("Setup completed successfully!")


if __name__ == "__main__":
    main()
