# Medical Speech Recognition Research Demo

**⚠️ RESEARCH AND EDUCATIONAL USE ONLY - NOT FOR CLINICAL USE ⚠️**

This project demonstrates medical speech recognition capabilities using state-of-the-art ASR models including Whisper and wav2vec2-medical. It includes advanced features for medical terminology recognition, speaker diarization, and transcription quality assessment.

## Features

- **Multiple ASR Models**: Whisper (base/large), wav2vec2-medical, fine-tuned variants
- **Medical Terminology**: Specialized vocabulary and domain adaptation
- **Speaker Diarization**: Distinguish between doctor and patient speech
- **Quality Assessment**: Confidence scores, uncertainty estimation
- **De-identification**: Automatic PHI detection and redaction
- **Interactive Demo**: Streamlit interface for audio upload and transcription
- **Comprehensive Evaluation**: WER, CER, medical term accuracy metrics

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Medical-Speech-Recognition-Research-Demo.git
cd Medical-Speech-Recognition-Research-Demo

# Install dependencies
pip install -r requirements.txt

# Install additional medical NLP models
python scripts/setup_medical_models.py
```

### Basic Usage

```python
from src.models.asr import MedicalASR
from src.data.preprocessing import AudioPreprocessor

# Initialize ASR system
asr = MedicalASR(model_name="whisper-large", medical_vocab=True)

# Load and preprocess audio
preprocessor = AudioPreprocessor()
audio_data = preprocessor.load_audio("path/to/medical_audio.wav")

# Transcribe with medical terminology
result = asr.transcribe(audio_data, speaker_diarization=True)

print(f"Transcription: {result['text']}")
print(f"Confidence: {result['confidence']:.2f}")
print(f"Speakers: {result['speakers']}")
```

### Interactive Demo

```bash
# Launch Streamlit demo
streamlit run demo/app.py
```

## Dataset Schema

The system expects audio files in common formats (WAV, MP3, M4A) with optional metadata:

```
data/
├── raw/                    # Original audio files
├── processed/             # Preprocessed audio
├── transcripts/           # Ground truth transcripts
├── synthetic/             # Generated synthetic medical audio
└── metadata.csv           # File metadata and annotations
```

## Training and Evaluation

### Training a Custom Model

```bash
# Train on medical speech data
python scripts/train.py --config configs/whisper_medical.yaml

# Fine-tune wav2vec2-medical
python scripts/finetune_wav2vec2.py --data_path data/medical_speech/
```

### Evaluation

```bash
# Run comprehensive evaluation
python scripts/evaluate.py --model_path models/whisper_medical/ --test_data data/test/

# Generate evaluation report
python scripts/generate_report.py --results_path results/evaluation/
```

## Metrics and Performance

- **Word Error Rate (WER)**: Primary metric for transcription accuracy
- **Character Error Rate (CER)**: Character-level accuracy
- **Medical Term Accuracy**: Specialized vocabulary recognition
- **Speaker Diarization F1**: Speaker identification performance
- **Confidence Calibration**: Reliability of uncertainty estimates

## Configuration

Models and training can be configured via YAML files in `configs/`:

```yaml
# configs/whisper_medical.yaml
model:
  name: "whisper-large"
  medical_vocab: true
  speaker_diarization: true

data:
  sample_rate: 16000
  max_duration: 30
  augmentation: true

training:
  batch_size: 16
  learning_rate: 1e-5
  epochs: 10
```

## Project Structure

```
src/
├── models/           # ASR model implementations
├── data/            # Data loading and preprocessing
├── losses/          # Custom loss functions
├── metrics/         # Evaluation metrics
├── utils/           # Utility functions
├── train/           # Training scripts
└── eval/            # Evaluation scripts

configs/             # Configuration files
scripts/             # Training and evaluation scripts
demo/                # Streamlit demo application
tests/               # Unit tests
assets/              # Sample outputs and visualizations
```

## Known Limitations

- Performance varies significantly across speakers and accents
- Medical terminology accuracy depends on training data quality
- Real-time processing may have latency constraints
- Speaker diarization accuracy decreases with overlapping speech

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure code passes linting and type checking
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this code in your research, please cite:

```bibtex
@software{medical_speech_recognition,
  title={Medical Speech Recognition: A Research Demo},
  author={Kryptologyst},
  year={2025},
  url={https://github.com/kryptologyst/Medical-Speech-Recognition-Research-Demo}
}
```

---

**⚠️ REMINDER: This software is for research and educational purposes only. Not intended for clinical use or medical diagnosis.**
# Medical-Speech-Recognition-Research-Demo
