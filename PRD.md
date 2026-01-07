Product Requirement Document
Project: Emotion-Aware Voice Service (Chatterbox-based)
Version: 1.0
1. Overview
We are building a real-time, emotion-aware voice service that powers our native desktop agent (Tauri + agentic layer) with speech recognition, emotion detection, and expressive speech synthesis.
The core differentiator is the ability to recognize user emotions from speech and adapt the agent’s voice tone in real time using Chatterbox TTS’s emotion exaggeration control.
(Decision) Chatterbox will run embedded inside the FastAPI service for v1 to reduce complexity; containerization may be added later.
This service runs as an isolated project under /voice, exposing a WebSocket + REST API for the desktop UI and agent to consume.
This service will primarily run on cloud-hosted GPU instances for production workloads, with a local CPU fallback for development and offline scenarios.
2. Goals & Non-Goals
Goals
Provide low-latency, bidirectional streaming voice pipeline:
Input: Microphone PCM → VAD → ASR → SER.
Output: Text + Emotion → Chatterbox TTS → streamed PCM back to UI.
Support explicit emotion mapping from SER results to Chatterbox emotion intensity.
Keep the service modular and swappable for each pipeline stage (ASR, SER, TTS).
This service will primarily run on cloud-hosted GPU instances for production workloads, with a local CPU fallback for development and offline scenarios.
Integrate seamlessly with agent orchestration and UI blob animations.
Non-Goals
No multi-party voice calls (future LiveKit upgrade possible).
No lip-sync avatars in v1.
No training of Chatterbox — will use prebuilt voices with style control.
3. Architecture
Mic → VAD (Silero) → ASR (faster-whisper) → SER (SpeechBrain) → Policy (JSON map) → TTS (Chatterbox) → Speaker
Gateway: FastAPI with REST (/tts) and WS (/voice) endpoints.
IPC: WebSocket streaming between UI and voice service.
Profiles: CPU-friendly & GPU-optimized configurations.
4. Detailed Requirements
4.1 Input Pipeline
Voice Activity Detection (VAD):
Library: silero-vad.
Gate non-speech; mark utterance start/end.
Configurable speech probability threshold (default: 0.6).
Automatic Speech Recognition (ASR):
Library: faster-whisper (small for CPU, medium-int8 for GPU).
Emit partial transcripts every ~300ms.
Language auto-detect (English default).
Speech Emotion Recognition (SER):
Library: speechbrain/emotion-recognition-wav2vec2-IEMOCAP.
Output: {emotion: anger|sad|happy|neutral, confidence: 0.0-1.0}.
Confidence threshold: 0.55 (below → “neutral”).
(Decision) If SER returns an unlisted label (surprise, fear, disgust, etc.), treat as "other".
4.2 Output Pipeline
TTS Engine:
Chatterbox (Resemble AI, open-source).
Parameters: voice_id, emotion_exaggeration (0.0-1.2), rate, pitch.
Voices stored in config/voices.json with metadata.
Emotion→Voice Mapping Policy:
JSON config mapping SER emotion to TTS params:
{
  "anger": { "exaggeration": 0.2, "rate": -0.1, "pitch": -0.05 },
  "sad":   { "exaggeration": 0.3, "rate": -0.15, "pitch": -0.02 },
  "happy": { "exaggeration": 0.6, "rate": 0.1,  "pitch": 0.05 },
  "neutral": { "exaggeration": 0.4, "rate": 0, "pitch": 0 },
  "other": { "exaggeration": 0.4, "rate": 0, "pitch": 0 }
}
Editable without code change.
4.3 API Specification
WebSocket /voice
Client→Server:
{ "type": "chunk", "pcm16": "base64...", "timeMs": 1234 }
{ "type": "eos" }
Server→Client:
{ "type": "asr", "text": "hello there", "partial": true }
{ "type": "ser", "emotion": "happy", "confidence": 0.76 }
{ "type": "tts", "audio": "base64..." }
(Decision) Add streaming TTS chunks over WS so audio playback can start while synthesis is still running. REST /tts remains for quick single-shot requests.
REST /tts
POST body:
{ "text": "How are you?", "emotion": "happy" }
Response: WAV audio bytes.
4.4 UI Integration
Emotion state updates feed into agentEmotion in UI state.
VoiceBlob animation tied to agentEmotion.
DevTools log shows {utterance, emotion, confidence} per turn.
(Decision) Apply a 300–500 ms debounce on emotion updates to avoid jitter in animations.
5. Performance Targets
First TTS audio frame:
GPU: ≤ 600ms
CPU: ≤ 1.2s
ASR partial latency: ≤ 300ms.
SER processing per utterance: ≤ 200ms.
6. Deployment Profiles
CPU profile:
faster-whisper small, Chatterbox CPU, SER on CPU.
GPU profile:
faster-whisper medium-int8, Chatterbox GPU, SER on GPU.
7. Security
(Decision) Implement a basic bearer token check for WS + REST endpoints in dev.
Prevents unauthorized local requests during voice cloning.
8. Testing & QA
Latency test: end-to-end measure from speech onset to playback start.
Emotion accuracy test: SER confusion matrix on test clips.
MOS-lite test: human listeners rate TTS expressiveness (internal staff).
(Decision) Add regression tests for voices.json emotion mapping to catch bad edits.
9. Risks & Mitigations
Risk: SER misclassification.
Mitigation: Confidence threshold + neutral/other fallback.
Risk: TTS startup lag.
Mitigation: Preload voices; stream from 300ms buffer.
Risk: Audio drift in long sessions.
Mitigation: Resample consistently (16kHz PCM).
10. Roadmap
v1.0: Single voice with emotion intensity control.
v1.1: Multiple selectable voices in UI.
v1.2: LiveKit integration for calls.
v2.0: Add multi-event SER (SenseVoice).