"""
Tests for pipeline components.
"""
import pytest
import numpy as np
from unittest.mock import MagicMock, patch

from src.models.messages import AudioChunk, VADResult, ASRResult, SERResult
from src.utils.audio import pcm16_to_numpy, numpy_to_pcm16, create_wav_bytes


def test_pcm16_to_numpy():
    """Test PCM16 to numpy conversion."""
    # Create test audio data
    test_audio = np.array([1000, -1000, 5000, -5000], dtype=np.int16)
    pcm16_data = test_audio.tobytes()
    
    # Convert and verify
    result = pcm16_to_numpy(pcm16_data)
    
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float32
    assert len(result) == len(test_audio)
    
    # Check normalization
    assert np.max(np.abs(result)) <= 1.0


def test_numpy_to_pcm16():
    """Test numpy to PCM16 conversion."""
    # Create test audio data
    test_audio = np.array([0.5, -0.5, 0.1, -0.1], dtype=np.float32)
    
    # Convert and verify
    pcm16_data = numpy_to_pcm16(test_audio)
    
    assert isinstance(pcm16_data, bytes)
    assert len(pcm16_data) == len(test_audio) * 2  # 2 bytes per sample


def test_create_wav_bytes():
    """Test WAV file creation."""
    # Create test audio data
    test_audio = np.array([0.5, -0.5, 0.1, -0.1], dtype=np.float32)
    
    # Create WAV bytes
    wav_bytes = create_wav_bytes(test_audio, sample_rate=16000)
    
    assert isinstance(wav_bytes, bytes)
    assert len(wav_bytes) > len(test_audio) * 2  # Should include WAV header


def test_audio_chunk_creation():
    """Test AudioChunk model."""
    test_data = b"test_audio_data"
    chunk = AudioChunk(
        data=test_data,
        timestamp_ms=1000,
        sample_rate=16000
    )
    
    assert chunk.data == test_data
    assert chunk.timestamp_ms == 1000
    assert chunk.sample_rate == 16000


def test_vad_result():
    """Test VADResult model."""
    result = VADResult(
        is_speech=True,
        confidence=0.8,
        timestamp_ms=1000
    )
    
    assert result.is_speech is True
    assert result.confidence == 0.8
    assert result.timestamp_ms == 1000


def test_asr_result():
    """Test ASRResult model."""
    result = ASRResult(
        text="Hello world",
        is_partial=True,
        confidence=0.9,
        timestamp_ms=1000
    )
    
    assert result.text == "Hello world"
    assert result.is_partial is True
    assert result.confidence == 0.9


def test_ser_result():
    """Test SERResult model."""
    result = SERResult(
        emotion="happy",
        confidence=0.8,
        raw_scores={"happy": 0.8, "neutral": 0.2},
        timestamp_ms=1000
    )
    
    assert result.emotion == "happy"
    assert result.confidence == 0.8
    assert result.raw_scores["happy"] == 0.8


@pytest.mark.asyncio
async def test_vad_component():
    """Test VAD component initialization."""
    from src.pipeline.vad import VoiceActivityDetector, VADConfig
    
    config = VADConfig(threshold=0.5)
    vad = VoiceActivityDetector(config)
    
    # Test that VAD can be created
    assert vad.config.threshold == 0.5
    assert vad.model is None  # Not initialized yet


@pytest.mark.asyncio
async def test_asr_component():
    """Test ASR component initialization."""
    from src.pipeline.asr import AutomaticSpeechRecognizer, ASRConfig
    
    config = ASRConfig(model_size="small", device="cpu")
    asr = AutomaticSpeechRecognizer(config)
    
    # Test that ASR can be created
    assert asr.config.model_size == "small"
    assert asr.model is None  # Not initialized yet


@pytest.mark.asyncio  
async def test_ser_component():
    """Test SER component initialization."""
    from src.pipeline.ser import SpeechEmotionRecognizer, SERConfig
    
    config = SERConfig(device="cpu")
    ser = SpeechEmotionRecognizer(config)
    
    # Test that SER can be created
    assert ser.config.device == "cpu"
    assert ser.classifier is None  # Not initialized yet
