#!/usr/bin/env python3
"""
Project 460: Medical Speech Recognition - Simple Example

⚠️ RESEARCH AND EDUCATIONAL USE ONLY - NOT FOR CLINICAL USE ⚠️

This is a simple example demonstrating basic medical speech recognition.
For the full implementation with advanced features, see the src/ directory.

Medical Speech Recognition enables automatic transcription of doctor-patient 
conversations, radiology dictations, or clinical notes using ASR systems.
"""

import os
import sys
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

try:
    from src.models.asr import MedicalASR
    from src.data.preprocessing import AudioPreprocessor
    from src.utils.device import get_device_info
    from src.utils.seeding import set_seed
    
    def main():
        """Simple example of medical speech recognition."""
        print("=" * 60)
        print("MEDICAL SPEECH RECOGNITION - SIMPLE EXAMPLE")
        print("=" * 60)
        print("⚠️  RESEARCH AND EDUCATIONAL USE ONLY - NOT FOR CLINICAL USE ⚠️")
        print()
        
        # Set random seed for reproducibility
        set_seed(42)
        
        # Print device information
        device_info = get_device_info()
        print(f"Device: {device_info['current_device']}")
        print(f"CUDA Available: {device_info['cuda_available']}")
        print(f"MPS Available: {device_info['mps_available']}")
        print()
        
        # Initialize ASR model
        print("Initializing Medical ASR model...")
        asr = MedicalASR(
            model_name="whisper-base",
            model_type="whisper",
            medical_vocab=True,
            speaker_diarization=False,
            device="auto",
            seed=42,
        )
        
        print("Model initialized successfully!")
        print()
        
        # Check if audio file exists
        audio_file = "medical_note.mp3"
        if not os.path.exists(audio_file):
            print(f"Audio file '{audio_file}' not found.")
            print("Please place a medical audio file named 'medical_note.mp3' in this directory.")
            print()
            print("For a full demo with synthetic data generation, run:")
            print("  python scripts/setup_medical_models.py")
            print("  streamlit run demo/app.py")
            return
        
        # Initialize preprocessor
        preprocessor = AudioPreprocessor()
        
        try:
            # Load and preprocess audio
            print(f"Loading audio file: {audio_file}")
            audio = preprocessor.load_audio(audio_file)
            processed_audio = preprocessor.preprocess_audio(audio)
            
            print(f"Audio duration: {len(processed_audio) / 16000:.2f} seconds")
            print()
            
            # Transcribe audio
            print("Transcribing medical speech...")
            result = asr.transcribe(processed_audio)
            
            # Display results
            print("=" * 60)
            print("TRANSCRIPTION RESULTS")
            print("=" * 60)
            print(f"Confidence: {result['confidence']:.3f}")
            print(f"Language: {result.get('language', 'Unknown')}")
            print()
            print("Transcribed Text:")
            print("-" * 40)
            print(result['text'])
            print("-" * 40)
            print()
            
            # Show model information
            model_info = asr.get_model_info()
            print("Model Information:")
            print(f"  Type: {model_info['model_type']}")
            print(f"  Name: {model_info['model_name']}")
            print(f"  Device: {model_info['device']}")
            
        except Exception as e:
            print(f"Error processing audio: {e}")
            print("Please ensure the audio file is in a supported format (WAV, MP3, M4A, FLAC)")
        
        print()
        print("=" * 60)
        print("⚠️  REMINDER: This is for research and educational use only.")
        print("   NOT INTENDED FOR CLINICAL USE OR MEDICAL DIAGNOSIS.")
        print("=" * 60)

    if __name__ == "__main__":
        main()

except ImportError as e:
    print("Error: Could not import required modules.")
    print("Please install dependencies:")
    print("  pip install -r requirements.txt")
    print()
    print("Then run the setup script:")
    print("  python scripts/setup_medical_models.py")
    print()
    print(f"Import error: {e}")