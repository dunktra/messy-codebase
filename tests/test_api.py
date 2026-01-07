"""
Tests for API endpoints.
"""
import pytest
import asyncio
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

# Import after setting up mocks to avoid model loading
with patch('src.pipeline.manager.VoicePipelineManager'), \
     patch('src.config.manager.get_config_manager'):
    from main import app


client = TestClient(app)


def test_root_endpoint():
    """Test root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "Emotion-Aware Voice Service"
    assert data["version"] == "1.0.0"


def test_health_endpoint():
    """Test health check endpoint."""
    with patch('src.config.manager.get_config_manager') as mock_config:
        mock_manager = MagicMock()
        mock_manager.load_voices.return_value = {"test": "voice"}
        mock_manager.load_emotion_mapping.return_value = {"neutral": "mapping"}
        mock_manager.load_profiles.return_value = {"profiles": {"cpu": {}}}
        mock_config.return_value = mock_manager
        
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"


def test_voices_endpoint():
    """Test voices listing endpoint."""
    with patch('src.config.manager.get_config_manager') as mock_config:
        mock_manager = MagicMock()
        mock_voice = MagicMock()
        mock_voice.name = "Test Voice"
        mock_voice.description = "Test Description"
        mock_voice.gender = "neutral"
        mock_voice.language = "en"
        
        mock_manager.load_voices.return_value = {"test_voice": mock_voice}
        mock_config.return_value = mock_manager
        
        response = client.get("/api/v1/voices")
        assert response.status_code == 200
        data = response.json()
        assert "voices" in data
        assert "test_voice" in data["voices"]


def test_emotions_endpoint():
    """Test emotions listing endpoint."""
    with patch('src.config.manager.get_config_manager') as mock_config:
        mock_manager = MagicMock()
        mock_emotion = MagicMock()
        mock_emotion.exaggeration = 0.6
        mock_emotion.rate = 0.1
        mock_emotion.pitch = 0.05
        
        mock_manager.load_emotion_mapping.return_value = {"happy": mock_emotion}
        mock_config.return_value = mock_manager
        
        response = client.get("/api/v1/emotions")
        assert response.status_code == 200
        data = response.json()
        assert "emotions" in data
        assert "happy" in data["emotions"]


def test_tts_endpoint_unauthorized():
    """Test TTS endpoint without authentication."""
    response = client.post("/api/v1/tts", json={"text": "Hello world"})
    assert response.status_code == 401


def test_tts_endpoint_invalid_emotion():
    """Test TTS endpoint with invalid emotion."""
    with patch('src.config.manager.get_config_manager') as mock_config:
        mock_manager = MagicMock()
        mock_manager.load_emotion_mapping.return_value = {"neutral": MagicMock()}
        mock_config.return_value = mock_manager
        
        response = client.post(
            "/api/v1/tts",
            json={"text": "Hello world", "emotion": "invalid_emotion"},
            headers={"Authorization": "Bearer default_dev_token"}
        )
        assert response.status_code == 400


@pytest.mark.asyncio
async def test_websocket_connection():
    """Test WebSocket connection (basic)."""
    # This would require more complex setup with actual WebSocket client
    # For now, just test that the endpoint exists
    from src.api.endpoints import websocket_voice_endpoint
    assert websocket_voice_endpoint is not None
