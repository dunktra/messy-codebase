"""
Voice Activity Detection using silero-vad 5.1.2.
"""
import torch
import numpy as np
import logging
from typing import Optional, Tuple
from dataclasses import dataclass

from ..models.messages import VADResult, AudioChunk

logger = logging.getLogger(__name__)


@dataclass
class VADConfig:
    """VAD configuration parameters for silero-vad 5.1.2."""
    threshold: float = 0.5  # Lowered default threshold for v5
    min_speech_duration_ms: int = 250
    min_silence_duration_ms: int = 100
    sample_rate: int = 16000  # v5 supports 8kHz and 16kHz
    # window_size_samples is no longer configurable in v5 (fixed at 512 for 16kHz)


class VoiceActivityDetector:
    """Voice Activity Detection using Silero VAD 5.1.2."""
    
    def __init__(self, config: VADConfig):
        self.config = config
        self.model = None
        self.vad_iterator = None
        self._speech_state = False
        self._speech_start_time: Optional[int] = None
        self._last_speech_time: Optional[int] = None
        
    async def initialize(self) -> None:
        """Initialize the VAD model using silero-vad 5.1.2 API."""
        try:
            # Try to use the new pip package API first
            try:
                from silero_vad import load_silero_vad, get_speech_timestamps, VADIterator
                
                self.model = load_silero_vad()
                self.get_speech_timestamps = get_speech_timestamps
                self.VADIterator = VADIterator
                
                # Initialize VAD iterator for streaming
                self.vad_iterator = VADIterator(
                    model=self.model,
                    threshold=self.config.threshold,
                    sampling_rate=self.config.sample_rate,
                    min_silence_duration_ms=self.config.min_silence_duration_ms,
                    speech_pad_ms=30  # Add some padding around speech segments
                )
                
                logger.info("VAD model initialized successfully using silero_vad package")
                
            except ImportError:
                # Fallback to torch.hub if pip package not available
                logger.warning("silero_vad package not found, falling back to torch.hub")
                
                model, utils = torch.hub.load(
                    repo_or_dir='snakers4/silero-vad',
                    model='silero_vad',
                    force_reload=False,
                    onnx=False
                )
                
                self.model = model
                self.model.eval()
                
                # Extract utility functions
                (get_speech_timestamps, _, read_audio, _, _) = utils
                self.get_speech_timestamps = get_speech_timestamps
                
                logger.info("VAD model initialized successfully using torch.hub")
            
        except Exception as e:
            logger.error(f"Failed to initialize VAD model: {e}")
            raise
            
    def detect_speech(self, audio_chunk: AudioChunk) -> VADResult:
        """Detect speech in an audio chunk using VAD 5.1.2."""
        if self.model is None:
            raise RuntimeError("VAD model not initialized")
            
        try:
            # Convert audio data to float32 array
            audio_array = np.frombuffer(audio_chunk.data, dtype=np.int16).astype(np.float32) / 32768.0
            
            # Use VADIterator for streaming if available (v5 API)
            if self.vad_iterator is not None:
                # VADIterator expects exactly 512 samples for 16kHz
                required_samples = 512 if self.config.sample_rate == 16000 else 256
                
                max_prob = 0.0
                is_speech = False
                
                if len(audio_array) < required_samples:
                    # Pad with zeros if too short
                    padded_audio = np.zeros(required_samples, dtype=np.float32)
                    padded_audio[:len(audio_array)] = audio_array
                    audio_tensor = torch.from_numpy(padded_audio)
                    
                    speech_dict = self.vad_iterator(audio_tensor)
                    if speech_dict is not None:
                        is_speech = speech_dict.get('speech', False)
                        max_prob = speech_dict.get('speech_prob', 0.0)
                    else:
                        is_speech = False
                        max_prob = 0.0
                    
                elif len(audio_array) >= required_samples:
                    # Split into 512-sample chunks and process each
                    num_chunks = len(audio_array) // required_samples
                    
                    for i in range(num_chunks):
                        start_idx = i * required_samples
                        end_idx = start_idx + required_samples
                        chunk = audio_array[start_idx:end_idx]
                        
                        chunk_tensor = torch.from_numpy(chunk)
                        speech_dict = self.vad_iterator(chunk_tensor)
                        
                        if speech_dict is not None:
                            chunk_is_speech = speech_dict.get('speech', False)
                            chunk_prob = speech_dict.get('speech_prob', 0.0)
                        else:
                            chunk_is_speech = False
                            chunk_prob = 0.0
                        
                        max_prob = max(max_prob, chunk_prob)
                        if chunk_is_speech:
                            is_speech = True
                    
                    # Process remaining samples if any
                    remaining_samples = len(audio_array) % required_samples
                    if remaining_samples > 0:
                        remaining_chunk = audio_array[-remaining_samples:]
                        padded_chunk = np.zeros(required_samples, dtype=np.float32)
                        padded_chunk[:remaining_samples] = remaining_chunk
                        
                        chunk_tensor = torch.from_numpy(padded_chunk)
                        speech_dict = self.vad_iterator(chunk_tensor)
                        
                        if speech_dict is not None:
                            chunk_is_speech = speech_dict.get('speech', False)
                            chunk_prob = speech_dict.get('speech_prob', 0.0)
                        else:
                            chunk_is_speech = False
                            chunk_prob = 0.0
                        
                        max_prob = max(max_prob, chunk_prob)
                        if chunk_is_speech:
                            is_speech = True
                
                speech_prob = max_prob
                logger.debug(f"VAD iterator result: is_speech={is_speech}, prob={speech_prob:.3f}, chunks_processed={len(audio_array)//required_samples + (1 if len(audio_array) % required_samples > 0 else 0)}")
                
            else:
                # Fallback to direct model inference (torch.hub API)
                # VAD v5 expects exactly 512 samples for 16kHz
                required_samples = 512 if self.config.sample_rate == 16000 else 256
                
                if len(audio_array) < required_samples:
                    # Pad with zeros if too short
                    padded_audio = np.zeros(required_samples, dtype=np.float32)
                    padded_audio[:len(audio_array)] = audio_array
                    audio_array = padded_audio
                    logger.debug(f"Padded audio from {len(audio_array)} to {required_samples} samples")
                    
                elif len(audio_array) > required_samples:
                    # Split into 512-sample chunks and process each
                    max_prob = 0.0
                    num_chunks = len(audio_array) // required_samples
                    
                    for i in range(num_chunks):
                        start_idx = i * required_samples
                        end_idx = start_idx + required_samples
                        chunk = audio_array[start_idx:end_idx]
                        
                        chunk_tensor = torch.from_numpy(chunk).unsqueeze(0)
                        with torch.no_grad():
                            chunk_prob = self.model(chunk_tensor, self.config.sample_rate).item()
                            max_prob = max(max_prob, chunk_prob)
                    
                    # Process remaining samples if any
                    remaining_samples = len(audio_array) % required_samples
                    if remaining_samples > 0:
                        remaining_chunk = np.zeros(required_samples, dtype=np.float32)
                        start_idx = num_chunks * required_samples
                        remaining_chunk[:remaining_samples] = audio_array[start_idx:]
                        
                        chunk_tensor = torch.from_numpy(remaining_chunk).unsqueeze(0)
                        with torch.no_grad():
                            chunk_prob = self.model(chunk_tensor, self.config.sample_rate).item()
                            max_prob = max(max_prob, chunk_prob)
                    
                    speech_prob = max_prob
                    logger.debug(f"Processed {num_chunks + (1 if remaining_samples > 0 else 0)} VAD chunks, max_prob={max_prob:.3f}")
                    
                else:
                    # Exactly the right size (512 samples)
                    audio_tensor = torch.from_numpy(audio_array).unsqueeze(0)
                    with torch.no_grad():
                        speech_prob = self.model(audio_tensor, self.config.sample_rate).item()
                    
                # Determine if speech is detected
                is_speech = speech_prob >= self.config.threshold
                
                logger.debug(f"VAD result: is_speech={is_speech}, prob={speech_prob:.3f} (threshold={self.config.threshold})")
            
            # Update speech state tracking
            self._update_speech_state(is_speech, audio_chunk.timestamp_ms)
            
            return VADResult(
                is_speech=is_speech,
                confidence=speech_prob,
                timestamp_ms=audio_chunk.timestamp_ms
            )
            
        except Exception as e:
            logger.error(f"VAD processing failed: {e}")
            # Return non-speech result on error
            return VADResult(
                is_speech=False,
                confidence=0.0,
                timestamp_ms=audio_chunk.timestamp_ms
            )
            
    def _update_speech_state(self, is_speech: bool, timestamp_ms: int) -> None:
        """Update internal speech state tracking."""
        if is_speech:
            if not self._speech_state:
                # Speech started
                self._speech_start_time = timestamp_ms
                logger.debug(f"Speech started at {timestamp_ms}ms")
                
            self._last_speech_time = timestamp_ms
            self._speech_state = True
            
        else:
            if self._speech_state and self._last_speech_time:
                # Check if silence duration is long enough to end speech
                silence_duration = timestamp_ms - self._last_speech_time
                if silence_duration >= self.config.min_silence_duration_ms:
                    logger.debug(f"Speech ended at {timestamp_ms}ms")
                    self._speech_state = False
                    self._speech_start_time = None
                    
    def get_speech_segments(self, audio_data: np.ndarray) -> list[Tuple[int, int]]:
        """Get speech segments from longer audio data using VAD 5.1.2."""
        if self.model is None:
            raise RuntimeError("VAD model not initialized")
            
        try:
            # Ensure audio data is float32
            if audio_data.dtype != np.float32:
                audio_data = audio_data.astype(np.float32)
                
            # Normalize if needed (assuming it's int16 range)
            if np.max(np.abs(audio_data)) > 1.0:
                audio_data = audio_data / 32768.0
                
            audio_tensor = torch.from_numpy(audio_data)
            
            # Get speech timestamps using v5 API
            speech_timestamps = self.get_speech_timestamps(
                audio_tensor,
                self.model,
                sampling_rate=self.config.sample_rate,
                threshold=self.config.threshold,
                min_speech_duration_ms=self.config.min_speech_duration_ms,
                min_silence_duration_ms=self.config.min_silence_duration_ms,
                return_seconds=False  # Return in samples, we'll convert to ms
            )
            
            # Convert to (start_ms, end_ms) tuples
            segments = []
            for segment in speech_timestamps:
                # Convert samples to milliseconds
                start_ms = int(segment['start'] * 1000 / self.config.sample_rate)
                end_ms = int(segment['end'] * 1000 / self.config.sample_rate)
                segments.append((start_ms, end_ms))
                
            logger.debug(f"Found {len(segments)} speech segments")
            return segments
            
        except Exception as e:
            logger.error(f"Speech segmentation failed: {e}")
            return []
            
    @property
    def is_speaking(self) -> bool:
        """Check if currently in a speech segment."""
        return self._speech_state
        
    @property 
    def current_speech_duration_ms(self) -> int:
        """Get duration of current speech segment."""
        if self._speech_state and self._speech_start_time:
            return max(0, self._last_speech_time - self._speech_start_time)
        return 0
