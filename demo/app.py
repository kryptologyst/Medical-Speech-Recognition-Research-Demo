"""Streamlit demo application for medical speech recognition."""

import io
import logging
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
import whisper
from plotly.subplots import make_subplots

from src.models.asr import MedicalASR
from src.data.preprocessing import AudioPreprocessor
from src.metrics.evaluation import MedicalASRMetrics
from src.utils.privacy import MedicalDeIdentifier

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Medical Speech Recognition Demo",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .medical-term {
        background-color: #e8f5e8;
        padding: 0.2rem 0.4rem;
        border-radius: 0.3rem;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Disclaimer banner
st.markdown("""
<div class="warning-box">
    <h4>⚠️ IMPORTANT DISCLAIMER</h4>
    <p><strong>This is a research and educational demonstration only.</strong></p>
    <ul>
        <li>NOT INTENDED FOR CLINICAL USE OR MEDICAL DIAGNOSIS</li>
        <li>NOT A SUBSTITUTE FOR PROFESSIONAL MEDICAL ADVICE</li>
        <li>NOT APPROVED FOR USE IN HEALTHCARE SETTINGS</li>
        <li>Accuracy may vary significantly across different speakers and medical terminology</li>
    </ul>
    <p><strong>USE AT YOUR OWN RISK</strong></p>
</div>
""", unsafe_allow_html=True)

# Main header
st.markdown('<h1 class="main-header">🏥 Medical Speech Recognition Demo</h1>', unsafe_allow_html=True)

# Sidebar configuration
st.sidebar.title("Configuration")

# Model selection
model_type = st.sidebar.selectbox(
    "Model Type",
    ["whisper", "wav2vec2"],
    help="Select the ASR model type"
)

model_size = st.sidebar.selectbox(
    "Model Size",
    ["base", "small", "medium", "large"] if model_type == "whisper" else ["base"],
    help="Select the model size (larger = more accurate but slower)"
)

# Feature toggles
medical_vocab = st.sidebar.checkbox(
    "Medical Vocabulary Enhancement",
    value=True,
    help="Enhance medical terminology recognition"
)

speaker_diarization = st.sidebar.checkbox(
    "Speaker Diarization",
    value=False,
    help="Distinguish between different speakers"
)

deidentification = st.sidebar.checkbox(
    "De-identification",
    value=True,
    help="Automatically detect and redact PHI"
)

# Initialize models (cached)
@st.cache_resource
def load_asr_model(model_type: str, model_size: str) -> MedicalASR:
    """Load ASR model with caching."""
    try:
        model = MedicalASR(
            model_name=model_size if model_type == "whisper" else "facebook/wav2vec2-base-960h",
            model_type=model_type,
            medical_vocab=True,
            speaker_diarization=False,  # Will be set per request
            device="auto",
            seed=42,
        )
        return model
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        return None

@st.cache_resource
def load_preprocessor() -> AudioPreprocessor:
    """Load audio preprocessor with caching."""
    return AudioPreprocessor(
        target_sample_rate=16000,
        normalize=True,
        remove_silence=True,
        noise_reduction=True,
    )

@st.cache_resource
def load_deidentifier() -> MedicalDeIdentifier:
    """Load de-identifier with caching."""
    return MedicalDeIdentifier(use_presidio=True)

# Load models
asr_model = load_asr_model(model_type, model_size)
preprocessor = load_preprocessor()
deidentifier = load_deidentifier()

if asr_model is None:
    st.error("Failed to load ASR model. Please check your installation.")
    st.stop()

# Main content
tab1, tab2, tab3, tab4 = st.tabs(["🎤 Audio Upload", "📊 Analysis", "🔒 Privacy", "📈 Metrics"])

with tab1:
    st.header("Audio Upload and Transcription")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload Medical Audio File",
        type=["wav", "mp3", "m4a", "flac"],
        help="Upload an audio file containing medical speech"
    )
    
    if uploaded_file is not None:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_file_path = tmp_file.name
        
        try:
            # Load and preprocess audio
            audio_data = preprocessor.load_audio(tmp_file_path)
            processed_audio = preprocessor.preprocess_audio(audio_data)
            
            # Display audio info
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Duration", f"{len(processed_audio) / 16000:.2f}s")
            with col2:
                st.metric("Sample Rate", "16 kHz")
            with col3:
                st.metric("Channels", "Mono")
            
            # Audio visualization
            st.subheader("Audio Waveform")
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                y=processed_audio,
                mode='lines',
                name='Audio Waveform',
                line=dict(color='blue', width=1)
            ))
            fig.update_layout(
                title="Audio Waveform",
                xaxis_title="Sample",
                yaxis_title="Amplitude",
                height=300
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Transcription
            if st.button("🎯 Transcribe Audio", type="primary"):
                with st.spinner("Transcribing audio..."):
                    try:
                        # Perform transcription
                        result = asr_model.transcribe(
                            processed_audio,
                            language="en",
                            temperature=0.0,
                        )
                        
                        # Display results
                        st.subheader("Transcription Results")
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Confidence", f"{result['confidence']:.2f}")
                        with col2:
                            st.metric("Language", result.get('language', 'Unknown'))
                        
                        # Display transcription text
                        st.text_area(
                            "Transcribed Text",
                            value=result['text'],
                            height=150,
                            help="The transcribed medical speech"
                        )
                        
                        # Store results in session state
                        st.session_state['transcription_result'] = result
                        st.session_state['original_audio'] = processed_audio
                        
                    except Exception as e:
                        st.error(f"Transcription failed: {e}")
        
        finally:
            # Clean up temporary file
            Path(tmp_file_path).unlink(missing_ok=True)

with tab2:
    st.header("Transcription Analysis")
    
    if 'transcription_result' in st.session_state:
        result = st.session_state['transcription_result']
        
        # Medical terminology analysis
        st.subheader("Medical Terminology Analysis")
        
        # Initialize metrics calculator
        metrics_calculator = MedicalASRMetrics()
        
        # Analyze medical terms
        medical_analysis = metrics_calculator.compute_medical_term_accuracy(
            [result['text']], [result['text']]  # Self-comparison for term detection
        )
        
        # Display medical term categories
        for category, metrics in medical_analysis.items():
            if metrics['total_terms'] > 0:
                st.markdown(f"**{category.title()}**: {metrics['correct_terms']}/{metrics['total_terms']} terms detected")
        
        # Speaker diarization (if enabled)
        if speaker_diarization and 'speakers' in result:
            st.subheader("Speaker Diarization")
            
            if result['speakers']:
                speakers_df = pd.DataFrame(result['speakers'])
                
                # Speaker timeline visualization
                fig = go.Figure()
                
                colors = px.colors.qualitative.Set3
                for i, speaker in enumerate(speakers_df['speaker'].unique()):
                    speaker_data = speakers_df[speakers_df['speaker'] == speaker]
                    
                    fig.add_trace(go.Scatter(
                        x=speaker_data['start'],
                        y=[i] * len(speaker_data),
                        mode='markers',
                        name=f"Speaker {speaker}",
                        marker=dict(
                            size=speaker_data['duration'] * 10,
                            color=colors[i % len(colors)]
                        )
                    ))
                
                fig.update_layout(
                    title="Speaker Timeline",
                    xaxis_title="Time (seconds)",
                    yaxis_title="Speaker",
                    height=300
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No speaker information available")
        
        # Confidence analysis
        st.subheader("Confidence Analysis")
        
        if 'segments' in result and result['segments']:
            segments_df = pd.DataFrame(result['segments'])
            
            # Confidence over time
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=segments_df['start'],
                y=segments_df['avg_logprob'],
                mode='lines+markers',
                name='Confidence',
                line=dict(color='green')
            ))
            fig.update_layout(
                title="Confidence Over Time",
                xaxis_title="Time (seconds)",
                yaxis_title="Confidence Score",
                height=300
            )
            st.plotly_chart(fig, use_container_width=True)
        
    else:
        st.info("Please upload and transcribe an audio file first.")

with tab3:
    st.header("Privacy and De-identification")
    
    if 'transcription_result' in st.session_state:
        result = st.session_state['transcription_result']
        
        # PHI detection
        st.subheader("PHI Detection")
        
        phi_check = deidentifier.check_phi_content(result['text'])
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("PHI Detected", "Yes" if phi_check['phi_detected'] else "No")
        with col2:
            st.metric("Risk Level", phi_check['risk_level'])
        with col3:
            st.metric("PHI Types", len(phi_check['phi_types']))
        
        if phi_check['phi_types']:
            st.warning(f"Detected PHI types: {', '.join(phi_check['phi_types'])}")
        
        # De-identification
        if deidentification:
            st.subheader("De-identification Results")
            
            deid_result = deidentifier.deidentify_text(
                result['text'],
                preserve_medical_terms=True
            )
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.text_area(
                    "Original Text",
                    value=deid_result['original_text'],
                    height=200,
                    help="Original transcription"
                )
            
            with col2:
                st.text_area(
                    "De-identified Text",
                    value=deid_result['deidentified_text'],
                    height=200,
                    help="Text with PHI redacted"
                )
            
            # Show identified entities
            if deid_result['identified_entities']:
                st.subheader("Identified Entities")
                entities_df = pd.DataFrame(deid_result['identified_entities'])
                st.dataframe(entities_df[['type', 'text', 'confidence']])
        
    else:
        st.info("Please upload and transcribe an audio file first.")

with tab4:
    st.header("Performance Metrics")
    
    if 'transcription_result' in st.session_state:
        result = st.session_state['transcription_result']
        
        # Basic metrics (simplified for demo)
        st.subheader("Basic Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Confidence", f"{result['confidence']:.3f}")
        with col2:
            st.metric("Text Length", len(result['text']))
        with col3:
            st.metric("Word Count", len(result['text'].split()))
        with col4:
            st.metric("Language", result.get('language', 'Unknown'))
        
        # Model information
        st.subheader("Model Information")
        model_info = asr_model.get_model_info()
        
        info_col1, info_col2 = st.columns(2)
        with info_col1:
            st.write(f"**Model Type:** {model_info['model_type']}")
            st.write(f"**Model Name:** {model_info['model_name']}")
        with info_col2:
            st.write(f"**Device:** {model_info['device']}")
            st.write(f"**Medical Vocab:** {'Enabled' if medical_vocab else 'Disabled'}")
        
        # Performance tips
        st.subheader("Performance Tips")
        st.info("""
        - Use clear, high-quality audio for best results
        - Speak at normal pace and volume
        - Minimize background noise
        - Use medical terminology for better recognition
        - Consider using larger models for improved accuracy
        """)
        
    else:
        st.info("Please upload and transcribe an audio file first.")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; font-size: 0.9rem;">
    <p><strong>Medical Speech Recognition Demo</strong> - Research and Educational Use Only</p>
    <p>⚠️ Not for clinical use or medical diagnosis</p>
</div>
""", unsafe_allow_html=True)
