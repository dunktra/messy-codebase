"""
Pytest configuration and fixtures.
"""
import pytest
import asyncio
import tempfile
import json
from pathlib import Path


@pytest.fixture(scope="session")
def event_loop():
    """Create an instance of the default event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def sample_audio_chunk():
    """Create a sample audio chunk for testing."""
    import numpy as np
    
    # Generate 100ms of sine wave at 440Hz
    duration = 0.1  # 100ms
    sample_rate = 16000
    t = np.linspace(0, duration, int(sample_rate * duration))
    audio_array = 0.5 * np.sin(2 * np.pi * 440 * t)
    
    # Convert to PCM16
    audio_int16 = (audio_array * 32767).astype(np.int16)
    
    from src.models.messages import AudioChunk
    return AudioChunk(
        data=audio_int16.tobytes(),
        timestamp_ms=1000,
        sample_rate=sample_rate
    )


@pytest.fixture
def mock_config_manager():
    """Create a mock configuration manager."""
    from unittest.mock import MagicMock
    from src.models.messages import EmotionMapping, VoiceConfig
    
    mock_manager = MagicMock()
    
    # Mock emotion mapping
    mock_manager.load_emotion_mapping.return_value = {
        "neutral": EmotionMapping(exaggeration=0.4, rate=0, pitch=0),
        "happy": EmotionMapping(exaggeration=0.6, rate=0.1, pitch=0.05)
    }
    
    # Mock voices
    mock_manager.load_voices.return_value = {
        "default": VoiceConfig(
            voice_id="default",
            name="Default Voice",
            description="Test voice",
            gender="neutral",
            language="en"
        )
    }
    
    # Mock profiles
    mock_manager.load_profiles.return_value = {
        "profiles": {
            "cpu": {
                "vad": {"threshold": 0.6},
                "asr": {"model_size": "small", "device": "cpu"},
                "ser": {"device": "cpu"},
                "tts": {"device": "cpu", "use_gpu": False}
            }
        }
    }
    
    mock_manager.get_emotion_params.return_value = EmotionMapping(
        exaggeration=0.4, rate=0, pitch=0
    )
    
    mock_manager.get_voice.return_value = VoiceConfig(
        voice_id="default",
        name="Default Voice", 
        description="Test voice",
        gender="neutral",
        language="en"
    )
    
    mock_manager.get_profile.return_value = {
        "vad": {"threshold": 0.6},
        "asr": {"model_size": "small", "device": "cpu"},
        "ser": {"device": "cpu"},
        "tts": {"device": "cpu", "use_gpu": False}
    }
    
    return mock_manager
