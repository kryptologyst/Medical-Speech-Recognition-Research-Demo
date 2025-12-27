# Quick Start Guide

## 🚀 Getting Started

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd medical-speech-recognition

# Install dependencies
pip install -r requirements.txt

# Setup medical models and vocabulary
python scripts/setup_medical_models.py
```

### 2. Basic Usage

```bash
# Run the simple example
python 0460.py

# Launch the interactive demo
streamlit run demo/app.py
```

### 3. Training and Evaluation

```bash
# Train a model
python scripts/train.py --config configs/whisper_medical.yaml

# Evaluate a model
python scripts/evaluate.py --model_path models/trained_model/
```

## 📁 Project Structure

- `src/` - Core source code
- `demo/` - Streamlit web application
- `configs/` - Configuration files
- `scripts/` - Training and evaluation scripts
- `tests/` - Test suite
- `data/` - Data directories

## ⚠️ Important Notes

- **Research/Education Only**: Not for clinical use
- **Privacy First**: Automatic PHI detection and de-identification
- **Comprehensive Testing**: Full test suite with CI/CD
- **Production Ready**: Modular, typed, documented code

## 🔧 Configuration

Edit `configs/whisper_medical.yaml` or `configs/wav2vec2_medical.yaml` to customize:
- Model parameters
- Data preprocessing
- Training settings
- Privacy options

## 📊 Evaluation

The system provides comprehensive metrics:
- WER/CER for ASR accuracy
- Medical terminology accuracy
- Speaker diarization performance
- Confidence calibration
- Privacy compliance

## 🆘 Troubleshooting

### Common Issues

1. **Import Errors**: Run `pip install -r requirements.txt`
2. **Model Loading**: Run `python scripts/setup_medical_models.py`
3. **Audio Format**: Supported formats: WAV, MP3, M4A, FLAC
4. **Memory Issues**: Use smaller models (whisper-base instead of whisper-large)

### Getting Help

- Check the README.md for detailed documentation
- Review the test suite in `tests/` for usage examples
- See `PROJECT_SUMMARY.md` for comprehensive overview

## 🎯 Next Steps

1. **Explore the Demo**: Try the Streamlit interface
2. **Run Tests**: `pytest tests/` to verify installation
3. **Customize**: Modify configs for your specific needs
4. **Extend**: Add new models or features to the framework

---

**Remember: This is for research and educational purposes only!**
