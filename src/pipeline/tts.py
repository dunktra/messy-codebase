"""
Text-to-Speech using Chatterbox (Resemble AI).
"""
import asyncio
import numpy as np
import logging
from typing import Optional, Dict, Any, AsyncGenerator
from dataclasses import dataclass
import time

from ..models.messages import TTSResult, EmotionMapping
from ..utils.audio import numpy_to_pcm16, create_wav_bytes

logger = logging.getLogger(__name__)


@dataclass
class TTSConfig:
    """TTS configuration parameters."""
    device: str = "cpu"  # cpu, cuda
    use_gpu: bool = False
    sample_rate: int = 16000
    streaming_chunk_size: int = 4096  # Audio chunk size for streaming
    preload_voices: bool = True


class TextToSpeechSynthesizer:
    """Text-to-Speech using Chatterbox with emotion control."""
    
    def __init__(self, config: TTSConfig):
        self.config = config
        self.engine = None
        self._preloaded_voices: Dict[str, Any] = {}
        
    async def initialize(self) -> None:
        """Initialize the TTS engine."""
        try:
            logger.info(f"Initializing Chatterbox TTS on {self.config.device}")
            
            # Initialize Chatterbox in thread pool
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, self._load_chatterbox_engine)
            
            logger.info("Chatterbox TTS initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize TTS engine: {e}")
            raise
            
    def _load_chatterbox_engine(self) -> None:
        """Load Chatterbox engine (called in thread pool)."""
        try:
            # Import Chatterbox TTS
            from chatterbox import ChatterboxTTS
            
            # Initialize Chatterbox TTS
            device = "cuda" if self.config.use_gpu and self.config.device == "cuda" else "cpu"
            self.engine = ChatterboxTTS.from_pretrained(device=device)
            
            logger.info(f"Chatterbox TTS engine loaded on {device}")
            
        except ImportError as e:
            logger.error(f"Chatterbox not available: {e}")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize Chatterbox: {e}")
            raise
            
    async def synthesize(self, 
                        text: str, 
                        voice_id: str,
                        emotion_params: EmotionMapping,
                        streaming: bool = False) -> AsyncGenerator[TTSResult, None]:
        """Synthesize speech with emotion control."""
        if self.engine is None:
            raise RuntimeError("TTS engine not initialized")
            
        try:
            logger.debug(f"Synthesizing: '{text}' with emotion params: {emotion_params}")
            
            # Run synthesis in thread pool
            loop = asyncio.get_event_loop()
            audio_data = await loop.run_in_executor(
                None,
                self._synthesize_audio,
                text, voice_id, emotion_params
            )
            
            if streaming:
                # Stream audio in chunks
                async for chunk in self._stream_audio_chunks(audio_data, voice_id, emotion_params):
                    yield chunk
            else:
                # Return complete audio
                yield TTSResult(
                    audio_data=audio_data,
                    sample_rate=self.config.sample_rate,
                    emotion_applied=f"exag:{emotion_params.exaggeration}|rate:{emotion_params.rate}|pitch:{emotion_params.pitch}",
                    voice_id=voice_id
                )
                
        except Exception as e:
            logger.error(f"TTS synthesis failed: {e}")
            raise
            
    def _synthesize_audio(self, text: str, voice_id: str, emotion_params: EmotionMapping) -> bytes:
        """Synthesize audio (called in thread pool)."""
        try:
            # Use Chatterbox TTS for synthesis
            logger.debug(f"Synthesizing with Chatterbox: exaggeration={emotion_params.exaggeration}")
            
            # Generate audio using Chatterbox with emotion control
            # Map our emotion params to Chatterbox parameters
            cfg_weight = self._map_emotion_to_cfg_weight(emotion_params)
            temperature = self._map_emotion_to_temperature(emotion_params)
            
            # Get voice configuration for audio prompt
            from ..config.manager import get_config_manager
            voice_config = get_config_manager().get_voice(voice_id)
            
            wav_tensor = self.engine.generate(
                text=text,
                exaggeration=emotion_params.exaggeration,
                cfg_weight=cfg_weight,
                temperature=temperature,
                audio_prompt_path=voice_config.audio_prompt_path,
                repetition_penalty=1.2,  # Default value
                min_p=0.05,             # Default value  
                top_p=1.0               # Default value
            )
            
            # Convert tensor to numpy array
            if hasattr(wav_tensor, 'cpu'):
                audio_array = wav_tensor.cpu().numpy()
            else:
                audio_array = np.array(wav_tensor)
            
            # Ensure correct shape (flatten if needed)
            if audio_array.ndim > 1:
                audio_array = audio_array.flatten()
                
            # Ensure correct sample rate (Chatterbox default is usually 22050)
            if hasattr(self.engine, 'sr') and self.engine.sr != self.config.sample_rate:
                from ..utils.audio import resample_audio
                audio_array = resample_audio(audio_array, self.engine.sr, self.config.sample_rate)
            
            # Convert to PCM16 bytes
            return numpy_to_pcm16(audio_array)
            
        except Exception as e:
            logger.error(f"Chatterbox audio synthesis failed: {e}")
            raise
            
    def _map_emotion_to_cfg_weight(self, emotion_params: EmotionMapping) -> float:
        """Map emotion parameters to Chatterbox cfg_weight."""
        # Lower cfg_weight for more expressive/dramatic speech
        # Higher cfg_weight for more controlled/neutral speech
        base_cfg = 0.5
        
        # Adjust based on exaggeration level
        if emotion_params.exaggeration >= 0.6:  # High exaggeration (happy, dramatic)
            return max(0.3, base_cfg - 0.2)
        elif emotion_params.exaggeration <= 0.3:  # Low exaggeration (sad, subdued)
            return min(0.7, base_cfg + 0.2)
        else:  # Medium exaggeration (neutral, moderate)
            return base_cfg
            
    def _map_emotion_to_temperature(self, emotion_params: EmotionMapping) -> float:
        """Map emotion parameters to Chatterbox temperature."""
        # Higher temperature for more varied/expressive speech
        # Lower temperature for more consistent speech
        base_temp = 0.8
        
        # Adjust based on exaggeration level
        if emotion_params.exaggeration >= 0.6:  # High exaggeration
            return min(1.0, base_temp + 0.1)
        elif emotion_params.exaggeration <= 0.3:  # Low exaggeration
            return max(0.6, base_temp - 0.2)
        else:  # Medium exaggeration
            return base_temp
            
    async def _stream_audio_chunks(self, 
                                  audio_data: bytes, 
                                  voice_id: str,
                                  emotion_params: EmotionMapping) -> AsyncGenerator[TTSResult, None]:
        """Stream audio data in chunks."""
        chunk_size = self.config.streaming_chunk_size
        total_chunks = (len(audio_data) + chunk_size - 1) // chunk_size
        
        for i in range(total_chunks):
            start_idx = i * chunk_size
            end_idx = min((i + 1) * chunk_size, len(audio_data))
            chunk_data = audio_data[start_idx:end_idx]
            
            is_final = (i == total_chunks - 1)
            
            yield TTSResult(
                audio_data=chunk_data,
                sample_rate=self.config.sample_rate,
                emotion_applied=f"exag:{emotion_params.exaggeration}|rate:{emotion_params.rate}|pitch:{emotion_params.pitch}",
                voice_id=voice_id
            )
            
            # Small delay to simulate realistic streaming
            if not is_final:
                await asyncio.sleep(0.05)  # 50ms delay between chunks
                
    async def preload_voice(self, voice_id: str) -> None:
        """Preload a voice for faster synthesis."""
        if self.config.preload_voices and voice_id not in self._preloaded_voices:
            try:
                logger.info(f"Preloading voice: {voice_id}")
                
                # Placeholder for actual voice preloading
                self._preloaded_voices[voice_id] = {"loaded": True}
                
                logger.info(f"Voice {voice_id} preloaded successfully")
                
            except Exception as e:
                logger.error(f"Failed to preload voice {voice_id}: {e}")
                
    def is_voice_preloaded(self, voice_id: str) -> bool:
        """Check if a voice is preloaded."""
        return voice_id in self._preloaded_voices
        
    async def synthesize_wav(self, 
                           text: str, 
                           voice_id: str,
                           emotion_params: EmotionMapping) -> bytes:
        """Synthesize speech and return as WAV file bytes."""
        try:
            # Get audio data
            audio_generator = self.synthesize(text, voice_id, emotion_params, streaming=False)
            tts_result = await audio_generator.__anext__()
            
            # Convert PCM to WAV
            audio_array = np.frombuffer(tts_result.audio_data, dtype=np.int16).astype(np.float32) / 32768.0
            wav_bytes = create_wav_bytes(audio_array, self.config.sample_rate)
            
            return wav_bytes
            
        except Exception as e:
            logger.error(f"WAV synthesis failed: {e}")
            raise
