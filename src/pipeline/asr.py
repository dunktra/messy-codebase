"""
Automatic Speech Recognition using faster-whisper.
"""
import asyncio
import numpy as np
import logging
import time
from typing import Optional, AsyncGenerator, Union
from dataclasses import dataclass
from faster_whisper import WhisperModel

from ..models.messages import ASRResult, AudioChunk

logger = logging.getLogger(__name__)


@dataclass
class ASRConfig:
    """ASR configuration parameters."""
    model_size: str = "small"  # small, medium, large
    device: str = "cpu"  # cpu, cuda
    compute_type: str = "int8"  # int8, float16, float32
    language: Optional[str] = None  # None for auto-detect, "en" for English
    partial_interval_ms: int = 300
    sample_rate: int = 16000


class AutomaticSpeechRecognizer:
    """Automatic Speech Recognition using faster-whisper."""
    
    def __init__(self, config: ASRConfig):
        self.config = config
        self.model: Optional[WhisperModel] = None
        self._audio_buffer = []
        self._last_partial_time = 0
        
    async def initialize(self) -> None:
        """Initialize the ASR model."""
        try:
            logger.info(f"Initializing ASR model: {self.config.model_size} on {self.config.device}")
            
            # Initialize in a thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            self.model = await loop.run_in_executor(
                None,
                lambda: WhisperModel(
                    self.config.model_size,
                    device=self.config.device,
                    compute_type=self.config.compute_type,
                    local_files_only=False
                )
            )
            
            logger.info("ASR model initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize ASR model: {e}")
            raise
            
    async def transcribe_streaming(self, audio_chunk: AudioChunk) -> Optional[ASRResult]:
        """Process audio chunk and return partial transcription if ready."""
        if self.model is None:
            raise RuntimeError("ASR model not initialized")
            
        # Add audio to buffer
        audio_array = np.frombuffer(audio_chunk.data, dtype=np.int16).astype(np.float32) / 32768.0
        self._audio_buffer.extend(audio_array)
        
        # Check if it's time for a partial result
        current_time = audio_chunk.timestamp_ms
        if current_time - self._last_partial_time >= self.config.partial_interval_ms:
            self._last_partial_time = current_time
            
            # Process accumulated audio
            if len(self._audio_buffer) > 0:
                return await self._process_audio_buffer(current_time, is_partial=True)
                
        return None
        
    async def transcribe_final(self, timestamp_ms: int) -> Optional[ASRResult]:
        """Process final audio buffer and return complete transcription."""
        if len(self._audio_buffer) > 0:
            result = await self._process_audio_buffer(timestamp_ms, is_partial=False)
            self._audio_buffer.clear()  # Clear buffer after final processing
            return result
        return None
        
    async def _process_audio_buffer(self, timestamp_ms: int, is_partial: bool) -> Optional[ASRResult]:
        """Process the current audio buffer."""
        try:
            if len(self._audio_buffer) == 0:
                logger.debug("ASR: Empty audio buffer")
                return None
                
            # Convert buffer to numpy array
            audio_array = np.array(self._audio_buffer, dtype=np.float32)
            
            # ENHANCED: Debug audio characteristics
            duration_s = len(audio_array) / self.config.sample_rate
            rms = np.sqrt(np.mean(audio_array**2))
            max_amp = np.max(np.abs(audio_array))
            logger.info(f"🎤 ASR {'partial' if is_partial else 'final'} processing: {len(audio_array)} samples, {duration_s:.2f}s, RMS={rms:.4f}, max_amp={max_amp:.4f}")
            
            # Minimum audio length check (100ms)
            min_samples = int(0.1 * self.config.sample_rate)
            if len(audio_array) < min_samples:
                logger.debug(f"ASR: Audio too short - {len(audio_array)} < {min_samples} samples")
                return None
                
            # Run transcription in thread pool
            loop = asyncio.get_event_loop()
            segments, info = await loop.run_in_executor(
                None,
                lambda: self.model.transcribe(
                    audio_array,
                    language=self.config.language,
                    beam_size=1 if is_partial else 5,  # Faster for partial results
                    word_timestamps=False,
                    vad_filter=False  # We already have VAD
                )
            )
            
            # Extract text from segments
            text_parts = []
            for i, segment in enumerate(segments):
                text_parts.append(segment.text.strip())
                logger.debug(f"ASR segment {i}: '{segment.text.strip()}' (start={segment.start:.2f}s, end={segment.end:.2f}s)")
                
            transcribed_text = " ".join(text_parts).strip()
            
            # ENHANCED: Debug transcription results
            logger.info(f"🎤 ASR {'partial' if is_partial else 'final'} result: '{transcribed_text}' (from {len(text_parts)} segments)")
            
            if transcribed_text:
                return ASRResult(
                    text=transcribed_text,
                    is_partial=is_partial,
                    confidence=None,  # faster-whisper doesn't provide confidence
                    timestamp_ms=timestamp_ms
                )
            else:
                logger.debug("ASR: No text transcribed from audio")
                
        except Exception as e:
            logger.error(f"ASR transcription failed: {e}")
            
        return None
        
    async def transcribe_streaming_buffer(self, audio_array: np.ndarray) -> Optional[ASRResult]:
        """Process audio array directly for streaming ASR."""
        try:
            if len(audio_array) == 0:
                return None
                
            # Minimum audio length check (100ms)
            min_samples = int(0.1 * self.config.sample_rate)
            if len(audio_array) < min_samples:
                return None
                
            # Run transcription in thread pool
            loop = asyncio.get_event_loop()
            segments, info = await loop.run_in_executor(
                None,
                lambda: self.model.transcribe(
                    audio_array,
                    language=self.config.language,
                    beam_size=1,  # Fast for streaming
                    word_timestamps=False,
                    vad_filter=False
                )
            )
            
            # Extract text from segments
            text_parts = []
            for segment in segments:
                text_parts.append(segment.text.strip())
                
            transcribed_text = " ".join(text_parts).strip()
            
            if transcribed_text:
                return ASRResult(
                    text=transcribed_text,
                    is_partial=True,
                    confidence=None,
                    timestamp_ms=int(time.time() * 1000)
                )
                
        except Exception as e:
            logger.error(f"ASR streaming buffer failed: {e}")
            
        return None
        
    async def transcribe_final_buffer(self, audio_array: np.ndarray) -> Optional[ASRResult]:
        """Process audio array for final ASR result."""
        try:
            if len(audio_array) == 0:
                return None
                
            # Run transcription in thread pool with higher quality
            loop = asyncio.get_event_loop()
            segments, info = await loop.run_in_executor(
                None,
                lambda: self.model.transcribe(
                    audio_array,
                    language=self.config.language,
                    beam_size=5,  # Higher quality for final
                    word_timestamps=False,
                    vad_filter=False
                )
            )
            
            # Extract text from segments
            text_parts = []
            for segment in segments:
                text_parts.append(segment.text.strip())
                
            transcribed_text = " ".join(text_parts).strip()
            
            if transcribed_text:
                return ASRResult(
                    text=transcribed_text,
                    is_partial=False,
                    confidence=None,
                    timestamp_ms=int(time.time() * 1000)
                )
                
        except Exception as e:
            logger.error(f"ASR final buffer failed: {e}")
            
        return None

    def reset_buffer(self) -> None:
        """Reset the audio buffer (call on EOS or error)."""
        self._audio_buffer.clear()
        self._last_partial_time = 0
        logger.debug("ASR buffer reset")
        
    @property
    def buffer_duration_ms(self) -> int:
        """Get current buffer duration in milliseconds."""
        if len(self._audio_buffer) == 0:
            return 0
        return int(len(self._audio_buffer) / self.config.sample_rate * 1000)
