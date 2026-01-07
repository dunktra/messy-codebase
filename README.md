# Emotion-Aware Voice Service v1.0

Real-time voice processing service with emotion recognition and adaptive speech synthesis using Chatterbox TTS.

## Architecture

```
Mic → VAD (Silero) → ASR (faster-whisper) → SER (SpeechBrain) → Policy (JSON map) → TTS (Chatterbox) → Speaker
```

## Features

- **Real-time Voice Processing**: WebSocket-based bidirectional streaming
- **Emotion Recognition**: SpeechBrain-powered emotion detection from voice
- **Adaptive TTS**: Chatterbox TTS with emotion-based parameter control
- **Multi-Profile Support**: CPU and GPU-optimized configurations
- **Hot-reloadable Configuration**: JSON-based emotion mapping and voice configs

## Quick Start

### 1. Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Set up environment
cp .env.example .env
# Edit .env with your configuration
```

### 2. Configuration

The service uses JSON configuration files:

- `config/voices.json` - Voice definitions and metadata
- `config/emotion_mapping.json` - Emotion → TTS parameter mapping
- `config/profiles.json` - CPU/GPU deployment profiles

### 3. Running the Service

```bash
# Development (CPU profile)
python main.py

# Production (auto-detect profile)
PROFILE=auto python main.py

# Specific profile
PROFILE=gpu python main.py
```

## API Endpoints

### WebSocket: `/voice`

Real-time bidirectional voice processing:

**Client → Server:**
```json
{"type": "chunk", "pcm16": "base64...", "timeMs": 1234}
{"type": "eos"}
```

**Server → Client:**
```json
{"type": "asr", "text": "hello there", "partial": true}
{"type": "ser", "emotion": "happy", "confidence": 0.76}
{"type": "tts", "audio": "base64..."}
```

### REST: `/api/v1/tts`

Single-shot TTS synthesis:

```bash
curl -X POST "http://localhost:8000/api/v1/tts" \
  -H "Authorization: Bearer your_token" \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello world", "emotion": "happy"}' \
  --output speech.wav
```

### Other Endpoints

- `GET /api/v1/health` - Health check
- `GET /api/v1/voices` - List available voices
- `GET /api/v1/emotions` - List emotion mappings
- `GET /api/v1/stats` - Service statistics
- `POST /api/v1/config/reload` - Reload configurations

## Performance Targets

- **GPU Profile**: First TTS audio frame ≤ 600ms
- **CPU Profile**: First TTS audio frame ≤ 1.2s
- **ASR Partial Latency**: ≤ 300ms
- **SER Processing**: ≤ 200ms per utterance

## Configuration

### Emotion Mapping

Customize emotion → TTS parameter mapping in `config/emotion_mapping.json`:

```json
{
  "emotion_mapping": {
    "happy": {
      "exaggeration": 0.6,
      "rate": 0.1,
      "pitch": 0.05
    }
  },
  "confidence_threshold": 0.55,
  "debounce_ms": 400
}
```

### Profiles

Switch between CPU and GPU configurations in `config/profiles.json`:

```json
{
  "profiles": {
    "cpu": {
      "asr": {"model_size": "small", "device": "cpu"},
      "tts": {"device": "cpu", "use_gpu": false}
    },
    "gpu": {
      "asr": {"model_size": "medium", "device": "cuda"},
      "tts": {"device": "cuda", "use_gpu": true}
    }
  }
}
```

## Testing

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_config.py

# Run with coverage
pytest --cov=src tests/
```

## Development

### Project Structure

```
voice/
├── main.py                 # FastAPI application entry
├── requirements.txt        # Dependencies
├── config/                 # Configuration files
│   ├── voices.json
│   ├── emotion_mapping.json
│   └── profiles.json
├── src/
│   ├── api/               # FastAPI routes and WebSocket handlers
│   ├── pipeline/          # Audio processing pipeline
│   ├── models/            # Data models
│   ├── config/            # Configuration management
│   └── utils/             # Utilities
└── tests/                 # Test suite
```

### Adding New Voices

1. Add voice configuration to `config/voices.json`
2. Restart service or call `/api/v1/config/reload`

### Customizing Emotions

1. Edit `config/emotion_mapping.json`
2. Hot-reload via `/api/v1/config/reload` (no restart needed)

## Security

- Bearer token authentication for all endpoints
- Configurable via `BEARER_TOKEN` environment variable
- Default development token provided for local testing

## Troubleshooting

### Common Issues

1. **GPU Not Detected**: Check CUDA installation and set `PROFILE=cpu`
2. **Model Download Failures**: Ensure internet connection for first run
3. **Audio Format Errors**: Ensure 16kHz PCM16 mono audio input
4. **High Latency**: Check profile selection and available hardware

### Logs

Service logs include:
- Component initialization status
- Processing latencies
- Error details with timestamps
- Performance metrics

Set `LOG_LEVEL=DEBUG` for verbose logging.
