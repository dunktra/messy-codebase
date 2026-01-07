"""
Audio processing utilities.
"""
import base64
import numpy as np
import logging
from typing import Union
import io
import wave

logger = logging.getLogger(__name__)


def pcm16_to_numpy(pcm16_data: Union[bytes, str]) -> np.ndarray:
    """Convert PCM16 data to numpy array."""
    if isinstance(pcm16_data, str):
        # Decode from base64
        pcm16_data = base64.b64decode(pcm16_data)
        
    # Convert bytes to numpy array (int16)
    audio_array = np.frombuffer(pcm16_data, dtype=np.int16)
    
    # Normalize to float32 [-1, 1] for ML models
    return audio_array.astype(np.float32) / 32768.0


def numpy_to_pcm16(audio_array: np.ndarray) -> bytes:
    """Convert numpy array to PCM16 bytes."""
    # Ensure audio is in correct range and format
    audio_array = np.clip(audio_array, -1.0, 1.0)
    
    # Convert to int16
    audio_int16 = (audio_array * 32767).astype(np.int16)
    
    return audio_int16.tobytes()


def numpy_to_base64_pcm16(audio_array: np.ndarray) -> str:
    """Convert numpy array to base64 encoded PCM16."""
    pcm16_data = numpy_to_pcm16(audio_array)
    return base64.b64encode(pcm16_data).decode('utf-8')


def create_wav_bytes(audio_array: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Create WAV file bytes from numpy array."""
    # Ensure audio is in correct format
    audio_array = np.clip(audio_array, -1.0, 1.0)
    audio_int16 = (audio_array * 32767).astype(np.int16)
    
    # Create WAV file in memory
    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, 'wb') as wav_file:
        wav_file.setnchannels(1)  # Mono
        wav_file.setsampwidth(2)  # 16-bit
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(audio_int16.tobytes())
    
    wav_buffer.seek(0)
    return wav_buffer.read()


def resample_audio(audio_array: np.ndarray, 
                   source_rate: int, 
                   target_rate: int = 16000) -> np.ndarray:
    """Resample audio to target sample rate."""
    if source_rate == target_rate:
        return audio_array
        
    try:
        import librosa
        return librosa.resample(audio_array, orig_sr=source_rate, target_sr=target_rate)
    except ImportError:
        logger.warning("librosa not available, using simple resampling")
        # Simple linear interpolation fallback
        ratio = target_rate / source_rate
        new_length = int(len(audio_array) * ratio)
        return np.interp(
            np.linspace(0, len(audio_array), new_length),
            np.arange(len(audio_array)),
            audio_array
        )


def validate_audio_format(audio_data: bytes, expected_sample_rate: int = 16000) -> bool:
    """Validate that audio data is in the expected format."""
    try:
        # Basic validation - check if data length makes sense
        num_samples = len(audio_data) // 2  # 16-bit = 2 bytes per sample
        duration_ms = (num_samples / expected_sample_rate) * 1000
        
        # Reasonable duration check (between 10ms and 30 seconds)
        if 10 <= duration_ms <= 30000:
            return True
        else:
            logger.warning(f"Audio duration {duration_ms}ms seems invalid")
            return False
            
    except Exception as e:
        logger.error(f"Audio validation failed: {e}")
        return False


def chunk_audio(audio_array: np.ndarray, 
                chunk_size_ms: int = 300, 
                sample_rate: int = 16000,
                overlap_ms: int = 50) -> list[np.ndarray]:
    """Split audio into overlapping chunks for streaming processing."""
    chunk_samples = int(chunk_size_ms * sample_rate / 1000)
    overlap_samples = int(overlap_ms * sample_rate / 1000)
    step_samples = chunk_samples - overlap_samples
    
    chunks = []
    start = 0
    
    while start < len(audio_array):
        end = min(start + chunk_samples, len(audio_array))
        chunk = audio_array[start:end]
        
        # Pad short chunks at the end
        if len(chunk) < chunk_samples:
            chunk = np.pad(chunk, (0, chunk_samples - len(chunk)), mode='constant')
            
        chunks.append(chunk)
        
        if end >= len(audio_array):
            break
            
        start += step_samples
        
    return chunks
