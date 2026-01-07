"""
Tests for configuration management.
"""
import pytest
import json
import tempfile
from pathlib import Path

from src.config.manager import ConfigManager
from src.models.messages import EmotionMapping, VoiceConfig


@pytest.fixture
def temp_config_dir():
    """Create a temporary config directory with test files."""
    with tempfile.TemporaryDirectory() as temp_dir:
        config_path = Path(temp_dir)
        
        # Create test emotion mapping
        emotion_config = {
            "emotion_mapping": {
                "happy": {"exaggeration": 0.6, "rate": 0.1, "pitch": 0.05},
                "neutral": {"exaggeration": 0.4, "rate": 0, "pitch": 0}
            },
            "confidence_threshold": 0.55
        }
        
        with open(config_path / "emotion_mapping.json", "w") as f:
            json.dump(emotion_config, f)
            
        # Create test voices
        voices_config = {
            "voices": {
                "test_voice": {
                    "name": "Test Voice",
                    "description": "Test voice",
                    "gender": "neutral",
                    "language": "en"
                }
            },
            "default_voice": "test_voice"
        }
        
        with open(config_path / "voices.json", "w") as f:
            json.dump(voices_config, f)
            
        # Create test profiles
        profiles_config = {
            "profiles": {
                "cpu": {
                    "vad": {"threshold": 0.5},
                    "asr": {"model_size": "small", "device": "cpu"},
                    "ser": {"device": "cpu"},
                    "tts": {"device": "cpu", "use_gpu": False}
                }
            },
            "default_profile": "cpu"
        }
        
        with open(config_path / "profiles.json", "w") as f:
            json.dump(profiles_config, f)
            
        yield temp_dir


def test_config_manager_emotion_mapping(temp_config_dir):
    """Test emotion mapping loading."""
    config_manager = ConfigManager(temp_config_dir)
    
    emotion_mapping = config_manager.load_emotion_mapping()
    
    assert "happy" in emotion_mapping
    assert "neutral" in emotion_mapping
    assert isinstance(emotion_mapping["happy"], EmotionMapping)
    assert emotion_mapping["happy"].exaggeration == 0.6


def test_config_manager_voices(temp_config_dir):
    """Test voice configuration loading."""
    config_manager = ConfigManager(temp_config_dir)
    
    voices = config_manager.load_voices()
    
    assert "test_voice" in voices
    assert isinstance(voices["test_voice"], VoiceConfig)
    assert voices["test_voice"].name == "Test Voice"


def test_emotion_params_with_confidence(temp_config_dir):
    """Test emotion parameter retrieval with confidence threshold."""
    config_manager = ConfigManager(temp_config_dir)
    
    # High confidence should return requested emotion
    params = config_manager.get_emotion_params("happy", 0.8)
    assert params.exaggeration == 0.6
    
    # Low confidence should return neutral
    params = config_manager.get_emotion_params("happy", 0.3)
    assert params.exaggeration == 0.4  # neutral emotion


def test_profile_loading(temp_config_dir):
    """Test profile configuration loading."""
    config_manager = ConfigManager(temp_config_dir)
    
    profile = config_manager.get_profile("cpu")
    
    assert profile["asr"]["model_size"] == "small"
    assert profile["asr"]["device"] == "cpu"
    assert profile["tts"]["use_gpu"] is False
