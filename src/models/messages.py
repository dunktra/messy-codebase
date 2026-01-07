"""
Data models for WebSocket and REST API messages.
"""
from typing import Optional, Union, Literal
from pydantic import BaseModel, Field
import base64


# WebSocket Message Types

# Client to Server Messages
class StartMessage(BaseModel):
    """Client handshake message to start session."""
    type: Literal["start"] = "start"
    format: str = Field(default="pcm16", description="Audio format")
    sampleRate: int = Field(default=16000, description="Audio sample rate")
    channels: int = Field(default=1, description="Number of audio channels")
    features: dict = Field(..., description="Feature configuration")


class AudioChunkMessage(BaseModel):
    """Client to server audio chunk message (JSON format)."""
    type: Literal["audio_chunk"] = "audio_chunk"
    seq: int = Field(..., description="Sequence number")
    pcm16: str = Field(..., description="Base64 encoded PCM16 audio data")
    timeMs: Optional[int] = Field(default=None, description="Timestamp in milliseconds")
    sampleRate: Optional[int] = Field(default=16000, description="Audio sample rate in Hz")


class EOSMessage(BaseModel):
    """End of speech message from client."""
    type: Literal["eos"] = "eos"


# Server to Client Messages
class ASRInterimMessage(BaseModel):
    """ASR interim result message from server to client."""
    type: Literal["asr_interim"] = "asr_interim"
    text: str = Field(..., description="Interim transcribed text")
    ts: int = Field(..., description="Server timestamp in milliseconds")
    seq: int = Field(..., description="Last processed sequence number")
    audioMs: int = Field(..., description="Total audio duration in milliseconds")
    model: str = Field(..., description="ASR model name")
    device: str = Field(..., description="Processing device (cpu/gpu)")


class ASRFinalMessage(BaseModel):
    """ASR final result message from server to client."""
    type: Literal["asr_final"] = "asr_final"
    text: str = Field(..., description="Final transcribed text")
    ts: int = Field(..., description="Server timestamp in milliseconds")
    seq: int = Field(..., description="Last processed sequence number")
    audioMs: int = Field(..., description="Total audio duration in milliseconds")
    model: str = Field(..., description="ASR model name")
    device: str = Field(..., description="Processing device (cpu/gpu)")


class SERMessage(BaseModel):
    """Speech Emotion Recognition result message."""
    type: Literal["ser"] = "ser"
    emotion: str = Field(..., description="Detected emotion")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    ts: int = Field(..., description="Server timestamp in milliseconds")
    reason: Optional[str] = Field(default=None, description="Reason when emotion is no_result")
    model: Optional[str] = Field(default=None, description="SER model name")
    device: Optional[str] = Field(default=None, description="Processing device (cpu/gpu)")


class TTSMessage(BaseModel):
    """TTS audio result message."""
    type: Literal["tts"] = "tts"
    audio: str = Field(..., description="Base64 encoded audio data")
    final: bool = Field(default=False, description="Whether this is the final audio chunk")


class HeartbeatMessage(BaseModel):
    """Server heartbeat message with stats."""
    type: Literal["heartbeat"] = "heartbeat"
    server_time: int = Field(..., description="Server timestamp in milliseconds")
    ts: float = Field(..., description="Server time as float")
    stats: dict = Field(..., description="Server processing statistics")


class ErrorMessage(BaseModel):
    """Server error message."""
    type: Literal["error"] = "error"
    code: str = Field(..., description="Error code")
    message: str = Field(..., description="Error message")
    detail: Optional[str] = Field(default=None, description="Additional error details")
    ts: int = Field(..., description="Server timestamp in milliseconds")


# Legacy messages for backward compatibility
class LegacyASRMessage(BaseModel):
    """Legacy ASR result message from server to client."""
    type: Literal["asr"] = "asr"
    text: str = Field(..., description="Transcribed text")
    partial: bool = Field(default=False, description="Whether this is a partial result")


# Alias for pipeline compatibility
ASRMessage = LegacyASRMessage


# Union type for all WebSocket messages
ClientMessage = Union[StartMessage, AudioChunkMessage, EOSMessage]
ServerMessage = Union[ASRInterimMessage, ASRFinalMessage, SERMessage, TTSMessage, HeartbeatMessage, ErrorMessage, LegacyASRMessage]


# REST API Models
class TTSRequest(BaseModel):
    """Request model for REST TTS endpoint."""
    text: str = Field(..., min_length=1, max_length=1000, description="Text to synthesize")
    emotion: Optional[str] = Field(default="neutral", description="Emotion for synthesis")
    voice_id: Optional[str] = Field(default=None, description="Voice ID to use")


class TTSResponse(BaseModel):
    """Response model for REST TTS endpoint."""
    audio_data: bytes = Field(..., description="WAV audio bytes")
    emotion_used: str = Field(..., description="Emotion that was applied")
    voice_id: str = Field(..., description="Voice ID that was used")


# Internal Pipeline Models
class AudioChunk(BaseModel):
    """Internal audio chunk representation."""
    data: bytes = Field(..., description="Raw PCM16 audio data")
    timestamp_ms: int = Field(..., description="Timestamp in milliseconds")
    sample_rate: int = Field(default=16000, description="Sample rate in Hz")


class VADResult(BaseModel):
    """Voice Activity Detection result."""
    is_speech: bool = Field(..., description="Whether speech was detected")
    confidence: float = Field(..., ge=0.0, le=1.0, description="VAD confidence")
    timestamp_ms: int = Field(..., description="Timestamp in milliseconds")


class ASRResult(BaseModel):
    """Automatic Speech Recognition result."""
    text: str = Field(..., description="Transcribed text")
    is_partial: bool = Field(..., description="Whether this is a partial result")
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="ASR confidence")
    timestamp_ms: int = Field(..., description="Timestamp in milliseconds")


class SERResult(BaseModel):
    """Speech Emotion Recognition result."""
    emotion: str = Field(..., description="Detected emotion")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    raw_scores: Optional[dict] = Field(default=None, description="Raw emotion scores")
    timestamp_ms: int = Field(..., description="Timestamp in milliseconds")


class TTSResult(BaseModel):
    """Text-to-Speech synthesis result."""
    audio_data: bytes = Field(..., description="Generated audio data")
    sample_rate: int = Field(default=16000, description="Audio sample rate")
    emotion_applied: str = Field(..., description="Emotion that was applied")
    voice_id: str = Field(..., description="Voice ID that was used")


# Configuration Models
class EmotionMapping(BaseModel):
    """Emotion to TTS parameter mapping."""
    exaggeration: float = Field(..., ge=0.0, le=1.2, description="Emotion exaggeration factor")
    rate: float = Field(..., ge=-0.5, le=0.5, description="Speech rate adjustment")
    pitch: float = Field(..., ge=-0.2, le=0.2, description="Pitch adjustment")


class VoiceConfig(BaseModel):
    """Voice configuration."""
    voice_id: str = Field(..., description="Unique voice identifier")
    name: str = Field(..., description="Human-readable voice name")
    description: str = Field(..., description="Voice description")
    gender: str = Field(..., description="Voice gender")
    language: str = Field(default="en", description="Voice language code")
    audio_prompt_path: Optional[str] = Field(default=None, description="Path to audio prompt for voice cloning")


# Error Models
class ErrorResponse(BaseModel):
    """Standard error response."""
    error: str = Field(..., description="Error message")
    error_code: Optional[str] = Field(default=None, description="Error code")
    timestamp_ms: int = Field(..., description="Error timestamp")
