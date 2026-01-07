"""
Main pipeline manager that orchestrates VAD, ASR, SER, and TTS components.
"""
import asyncio
import logging
import numpy as np
from typing import Optional, AsyncGenerator, Dict, Any
from dataclasses import dataclass
import time

from .vad import VoiceActivityDetector, VADConfig
from .asr import AutomaticSpeechRecognizer, ASRConfig  
from .ser import SpeechEmotionRecognizer, SERConfig
from .tts import TextToSpeechSynthesizer, TTSConfig

from ..models.messages import (
    AudioChunk, VADResult, ASRResult, SERResult, TTSResult,
    ServerMessage, ASRMessage, SERMessage, TTSMessage
)
from ..config.manager import get_config_manager

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Pipeline configuration combining all component configs."""
    vad: VADConfig
    asr: ASRConfig
    ser: SERConfig
    tts: TTSConfig
    
    
class VoicePipelineManager:
    """Manages the complete voice processing pipeline."""
    
    def __init__(self, profile_name: str = "cpu"):
        self.profile_name = profile_name
        self.config_manager = get_config_manager()
        self.pipeline_config: Optional[PipelineConfig] = None
        
        # Pipeline components (lazy loaded)
        self.vad: Optional[VoiceActivityDetector] = None
        self.asr: Optional[AutomaticSpeechRecognizer] = None
        self.ser: Optional[SpeechEmotionRecognizer] = None
        self.tts: Optional[TextToSpeechSynthesizer] = None
        
        # Lazy loading flags
        self._vad_initialized = False
        self._asr_initialized = False
        self._ser_initialized = False
        self._tts_initialized = False
        self._config_loaded = False
        
        # State tracking
        self._accumulated_audio = []
        self._last_emotion_update = 0
        self._current_emotion = "neutral"
        self._emotion_debounce_ms = 400
        
        # Chunk queueing for lazy loading
        self._pending_chunks = []
        self._processing_chunks = False
        
        # Audio duration tracking and thresholds
        self._total_audio_duration_ms = 0
        self._last_speech_time_ms = 0
        self._silence_duration_ms = 0
        self._min_asr_duration_ms = 500  # 0.5s minimum for ASR
        self._min_eos_silence_ms = 5000  # 5.0s silence before EOS (increased for longer speech)
        self._ser_confidence_threshold = 0.6  # Suppress SER below 0.6
        
    async def initialize(self) -> None:
        """Initialize pipeline configuration only (lazy load components on demand)."""
        start_time = time.time()
        logger.info(f"🚀 LAZY INITIALIZING voice pipeline with profile: {self.profile_name}")
        
        try:
            # Load profile configuration
            profile_config = self.config_manager.get_profile(self.profile_name)
            emotion_config = self.config_manager._load_json_file("emotion_mapping.json")
            self._emotion_debounce_ms = emotion_config.get("debounce_ms", 400)
            
            # Create component configurations
            self.pipeline_config = PipelineConfig(
                vad=VADConfig(**profile_config["vad"]),
                asr=ASRConfig(**profile_config["asr"]),
                ser=SERConfig(**profile_config["ser"]),
                tts=TTSConfig(**profile_config["tts"])
            )
            logger.info(f"🔧 Pipeline config created: VAD threshold={self.pipeline_config.vad.threshold}")
            
            # Mark config as loaded
            self._config_loaded = True
            
            initialization_time = time.time() - start_time
            logger.info(f"🎉 Pipeline configuration loaded in {initialization_time:.2f}s (models will load on demand)")
            
        except Exception as e:
            logger.error(f"❌ Pipeline configuration failed: {e}")
            raise
    
    async def _ensure_vad_loaded(self) -> bool:
        """Lazy load VAD component with timeout."""
        if self._vad_initialized and self.vad is not None:
            return True
            
        try:
            logger.info("🔧 Lazy loading VAD...")
            start_time = time.time()
            self.vad = VoiceActivityDetector(self.pipeline_config.vad)
            await asyncio.wait_for(self.vad.initialize(), timeout=30.0)
            self._vad_initialized = True
            load_time = time.time() - start_time
            logger.info(f"✅ VAD lazy loaded successfully in {load_time:.2f}s")
            return True
        except asyncio.TimeoutError:
            logger.error("❌ VAD lazy loading timed out after 30s!")
            return False
        except Exception as e:
            logger.error(f"❌ VAD lazy loading failed: {e}")
            return False
    
    async def _ensure_asr_loaded(self) -> bool:
        """Lazy load ASR component with timeout."""
        if self._asr_initialized and self.asr is not None:
            return True
            
        try:
            logger.info("🔧 Lazy loading ASR...")
            start_time = time.time()
            self.asr = AutomaticSpeechRecognizer(self.pipeline_config.asr)
            await asyncio.wait_for(self.asr.initialize(), timeout=30.0)
            self._asr_initialized = True
            load_time = time.time() - start_time
            logger.info(f"✅ ASR lazy loaded successfully in {load_time:.2f}s")
            return True
        except asyncio.TimeoutError:
            logger.error("❌ ASR lazy loading timed out after 30s!")
            return False
        except Exception as e:
            logger.error(f"❌ ASR lazy loading failed: {e}")
            return False
    
    async def _ensure_ser_loaded(self) -> bool:
        """Lazy load SER component with timeout."""
        if self._ser_initialized and self.ser is not None:
            return True
            
        try:
            logger.info("🔧 Lazy loading SER...")
            start_time = time.time()
            self.ser = SpeechEmotionRecognizer(self.pipeline_config.ser)
            await asyncio.wait_for(self.ser.initialize(), timeout=180.0)  # 3 minutes for SER
            self._ser_initialized = True
            load_time = time.time() - start_time
            logger.info(f"✅ SER lazy loaded successfully in {load_time:.2f}s")
            return True
        except asyncio.TimeoutError:
            logger.error("❌ SER lazy loading timed out after 180s!")
            return False
        except Exception as e:
            logger.error(f"❌ SER lazy loading failed: {e}")
            return False
    
    async def _ensure_tts_loaded(self) -> bool:
        """Lazy load TTS component with timeout."""
        if self._tts_initialized and self.tts is not None:
            return True
            
        try:
            logger.info("🔧 Lazy loading TTS...")
            start_time = time.time()
            self.tts = TextToSpeechSynthesizer(self.pipeline_config.tts)
            await asyncio.wait_for(self.tts.initialize(), timeout=240.0)  # 4 minutes for TTS
            self._tts_initialized = True
            load_time = time.time() - start_time
            logger.info(f"✅ TTS lazy loaded successfully in {load_time:.2f}s")
            return True
        except asyncio.TimeoutError:
            logger.error("❌ TTS lazy loading timed out after 240s!")
            return False
        except Exception as e:
            logger.error(f"❌ TTS lazy loading failed: {e}")
            return False
        
    async def process_audio_chunk(self, audio_chunk: AudioChunk) -> AsyncGenerator[ServerMessage, None]:
        """Process incoming audio chunk through the pipeline with queueing."""
        if not self._config_loaded:
            logger.error("❌ Pipeline config not loaded!")
            raise RuntimeError("Pipeline config not loaded")
            
        try:
            # DEBUG: Check audio amplitude
            import numpy as np
            audio_array = np.frombuffer(audio_chunk.data, dtype=np.int16)
            max_amplitude = np.max(np.abs(audio_array)) / 32768.0
            logger.info(f"🎙️ 🔄 QUEUING audio chunk: {len(audio_chunk.data)} bytes, timestamp={audio_chunk.timestamp_ms}, max_amp={max_amplitude:.4f}, samples={len(audio_array)}")
            
            # Add chunk to queue
            self._pending_chunks.append(audio_chunk)
            
            # If not already processing, start processing queue
            if not self._processing_chunks:
                self._processing_chunks = True
                try:
                    async for message in self._process_chunk_queue():
                        yield message
                finally:
                    self._processing_chunks = False
            
        except Exception as e:
            logger.error(f"❌ Audio chunk queueing failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            
    async def _process_chunk_queue(self) -> AsyncGenerator[ServerMessage, None]:
        """Process all queued chunks with lazy loading coordination."""
        logger.info(f"🎙️ 🚀 STARTING chunk queue processing: {len(self._pending_chunks)} chunks queued")
        
        # Pre-load essential models with first chunk
        if self._pending_chunks:
            logger.info("🎙️ 🚀 TRIGGERING lazy loading with first chunk...")
            
            # Ensure VAD and ASR are loaded before processing any chunks
            if not await self._ensure_vad_loaded():
                logger.error("❌ Failed to load VAD model - dropping all chunks")
                self._pending_chunks.clear()
                return
                
            if not await self._ensure_asr_loaded():
                logger.error("❌ Failed to load ASR model - dropping all chunks")
                self._pending_chunks.clear()
                return
                
            logger.info("🎙️ ✅ Essential models loaded, processing queued chunks...")
        
        # Process all queued chunks
        chunks_to_process = self._pending_chunks.copy()
        self._pending_chunks.clear()
        
        for i, audio_chunk in enumerate(chunks_to_process):
            logger.info(f"🎙️ 📊 PROCESSING queued chunk {i+1}/{len(chunks_to_process)}: {len(audio_chunk.data)} bytes")
            
            async for message in self._process_single_chunk(audio_chunk):
                yield message
        
        logger.info(f"🎙️ ✅ Completed processing {len(chunks_to_process)} queued chunks")
        
    async def _process_single_chunk(self, audio_chunk: AudioChunk) -> AsyncGenerator[ServerMessage, None]:
        """Process a single audio chunk through the pipeline."""
        try:
            # DEBUG: Check audio amplitude and calculate duration
            import numpy as np
            audio_array = np.frombuffer(audio_chunk.data, dtype=np.int16)
            max_amplitude = np.max(np.abs(audio_array)) / 32768.0
            chunk_duration_ms = (len(audio_array) * 1000) // audio_chunk.sample_rate
            
            # Update total audio duration
            self._total_audio_duration_ms += chunk_duration_ms
            
            logger.info(f"🎙️ 🔍 PROCESSING chunk: {len(audio_array)} samples, {chunk_duration_ms}ms, max_amp={max_amplitude:.4f}, total_duration={self._total_audio_duration_ms}ms")
            
            # Step 1: Voice Activity Detection (models already loaded)
            vad_result = self.vad.detect_speech(audio_chunk)
            
            # DEBUG: Log VAD results for troubleshooting  
            logger.info(f"🎙️ 📊 VAD result: is_speech={vad_result.is_speech}, "
                        f"confidence={vad_result.confidence:.3f}, "
                        f"threshold={self.pipeline_config.vad.threshold}")
            
            current_time_ms = int(time.time() * 1000)
            
            if vad_result.is_speech:
                logger.info(f"🎙️ 🗣️ SPEECH DETECTED! Processing audio chunk...")
                
                # Update speech timing
                self._last_speech_time_ms = current_time_ms
                self._silence_duration_ms = 0
                
                # Step 2: Add to accumulated audio for ASR
                self._accumulated_audio.append(audio_chunk)
                logger.info(f"🎙️ 📊 Added chunk to buffer (buffer has {len(self._accumulated_audio)} chunks)")
                
                # Step 3: ASR - ALWAYS run streaming ASR for each chunk (after initial threshold)
                accumulated_duration_ms = sum((len(np.frombuffer(chunk.data, dtype=np.int16)) * 1000) // chunk.sample_rate 
                                             for chunk in self._accumulated_audio)
                
                logger.info(f"🎙️ 🎤 ASR timing check: accumulated={accumulated_duration_ms}ms, min_required={self._min_asr_duration_ms}ms")
                
                # FIXED: Always run ASR once we have minimum audio, not just the first time
                if accumulated_duration_ms >= self._min_asr_duration_ms:
                    logger.info(f"🎙️ 🎤 Step 3: Running streaming ASR with {accumulated_duration_ms}ms of audio...")
                    try:
                        # FIXED: Pass current chunk for streaming processing (ASR manages its own buffer)
                        asr_result = await self.asr.transcribe_streaming(audio_chunk)
                        if asr_result:
                            logger.info(f"🎙️ ✅ 🎤 ASR streaming result: '{asr_result.text}' (partial={asr_result.is_partial})")
                            yield ASRMessage(
                                text=asr_result.text,
                                partial=asr_result.is_partial
                            )
                        else:
                            logger.debug("🎙️ ⏳ ASR streaming - no result yet")
                    except Exception as asr_error:
                        logger.error(f"🎙️ ❌ ASR streaming failed: {asr_error}")
                        import traceback
                        logger.error(traceback.format_exc())
                else:
                    logger.info(f"🎙️ ⏳ Skipping ASR - need {self._min_asr_duration_ms - accumulated_duration_ms}ms more audio")
                    
                # Step 4: SER - PROGRESSIVE processing every few chunks
                if len(self._accumulated_audio) >= 3:  # Require 3+ chunks for SER
                    logger.info(f"🎙️ 🎭 Step 4: Running progressive SER for {len(self._accumulated_audio)} chunks")
                    
                    # Start SER loading in background if not already loaded
                    if not self._ser_initialized:
                        logger.info(f"🎙️ 🔄 Starting SER lazy loading in background...")
                        # Don't await - let it load in background
                        asyncio.create_task(self._ensure_ser_loaded())
                    
                    try:
                        if self._ser_initialized:
                            # FIXED: Process SER progressively, not just once at 3 chunks
                            ser_result = await self._process_emotion_recognition_with_confidence()
                            if ser_result:
                                logger.info(f"🎙️ ✅ 🎭 Progressive SER: {ser_result.emotion} (confidence={ser_result.confidence:.2f})")
                                yield SERMessage(
                                    emotion=ser_result.emotion,
                                    confidence=ser_result.confidence
                                )
                            else:
                                logger.debug(f"🎙️ 🎭 SER confidence too low, suppressing result")
                        else:
                            logger.debug(f"🎙️ 🔄 SER still loading, will process emotions later")
                    except Exception as ser_error:
                        logger.error(f"🎙️ ❌ SER processing failed: {ser_error}")
                        import traceback
                        logger.error(traceback.format_exc())
                else:
                    logger.debug(f"🎙️ ⏳ Queueing chunks for SER - have {len(self._accumulated_audio)}/3 chunks")
            else:
                # Track silence duration
                if self._last_speech_time_ms > 0:
                    self._silence_duration_ms = current_time_ms - self._last_speech_time_ms
                    logger.info(f"🎙️ 🔇 Silence: {self._silence_duration_ms}ms (need {self._min_eos_silence_ms}ms for auto-EOS)")
                else:
                    logger.info(f"🎙️ 🔇 No speech detected in chunk (confidence={vad_result.confidence:.3f}, threshold={self.pipeline_config.vad.threshold})")
                    
        except Exception as e:
            logger.error(f"❌ Single chunk processing failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            
    async def process_end_of_speech(self) -> AsyncGenerator[ServerMessage, None]:
        """Process end of speech signal and ensure responses are sent."""
        try:
            logger.info("🎯 ⭐ PROCESSING end of speech signal")
            
            # Process any remaining queued chunks first
            if self._pending_chunks:
                logger.info(f"🎯 🔄 Processing {len(self._pending_chunks)} remaining chunks before EOS...")
                if not self._processing_chunks:
                    self._processing_chunks = True
                    try:
                        async for message in self._process_chunk_queue():
                            yield message
                    finally:
                        self._processing_chunks = False
            
            # Ensure essential models are loaded for final processing
            logger.info("🎯 🔧 Ensuring models loaded for final processing...")
            if not await self._ensure_asr_loaded():
                logger.error("❌ Failed to load ASR model for final processing")
                return
                
            current_time = int(time.time() * 1000)
            logger.info(f"🎯 🎤 Processing final ASR at time {current_time}")
            final_asr = await self.asr.transcribe_final(current_time)
            final_text = ""
            
            if final_asr:
                final_text = final_asr.text
                logger.info(f"🎯 Final ASR result: '{final_text}'")
                yield ASRMessage(
                    text=final_asr.text,
                    partial=False
                )
            else:
                logger.info("🎯 No final ASR result")
                
            # Final emotion recognition on accumulated audio
            if self._accumulated_audio:
                logger.info("🎯 🎭 Ensuring SER loaded for final emotion processing...")
                if not await self._ensure_ser_loaded():
                    logger.warning("⚠️ SER model failed to load, returning no_result")
                    yield SERMessage(
                        emotion="no_result",
                        confidence=0.0,
                        ts=int(time.time() * 1000)
                    )
                else:
                    logger.info(f"🎯 🎭 Processing final emotion recognition with {len(self._accumulated_audio)} audio chunks")
                    ser_result = await self._process_emotion_recognition_with_confidence()
                    if ser_result and ser_result.confidence >= self._ser_confidence_threshold:
                        logger.info(f"🎯 ✅ Final emotion: {ser_result.emotion} (confidence={ser_result.confidence:.3f})")
                        yield SERMessage(
                            emotion=ser_result.emotion,
                            confidence=ser_result.confidence
                        )
                    else:
                        logger.info(f"🎯 ⚠️ Final SER confidence too low or no result, returning no_result")
                        yield SERMessage(
                            emotion="no_result",
                            confidence=0.0
                        )
            else:
                logger.info("🎯 ⚠️ No accumulated audio for emotion recognition, returning no_result")
                yield SERMessage(
                    emotion="no_result",
                    confidence=0.0,
                    ts=int(time.time() * 1000)
                )
                
            # Generate TTS audio if we have final text (lazy load)
            if final_text.strip():
                logger.info("🎯 Lazy loading TTS for speech synthesis...")
                if not await self._ensure_tts_loaded():
                    logger.error("❌ Failed to load TTS model")
                    return
                    
                logger.info(f"🎯 Generating TTS for: '{final_text}' with emotion: {self._current_emotion}")
                tts_chunk_count = 0
                async for tts_message in self.synthesize_speech(
                    text=final_text,
                    emotion=self._current_emotion,
                    streaming=True
                ):
                    tts_chunk_count += 1
                    logger.debug(f"🎯 Yielding TTS chunk {tts_chunk_count}")
                    yield tts_message
                logger.info(f"🎯 TTS generation complete - {tts_chunk_count} chunks")
            else:
                logger.info("🎯 No final text for TTS generation")
                
            # Reset pipeline state
            logger.debug("🎯 Resetting pipeline state")
            self.asr.reset_buffer()
            self._accumulated_audio.clear()
            self._total_audio_duration_ms = 0
            self._last_speech_time_ms = 0
            self._silence_duration_ms = 0
            logger.info("🎯 End of speech processing complete")
            
        except Exception as e:
            logger.error(f"End of speech processing failed: {e}")
            
    async def synthesize_speech(self, 
                              text: str, 
                              emotion: Optional[str] = None,
                              voice_id: Optional[str] = None,
                              streaming: bool = True) -> AsyncGenerator[TTSMessage, None]:
        """Synthesize speech with emotion control."""
        if not self._config_loaded:
            raise RuntimeError("Pipeline config not loaded")
            
        # Lazy load TTS
        if not await self._ensure_tts_loaded():
            raise RuntimeError("Failed to load TTS model")
            
        try:
            # Use current emotion if not specified
            if emotion is None:
                emotion = self._current_emotion
                
            # Get voice configuration
            voice_config = self.config_manager.get_voice(voice_id)
            
            # Get emotion parameters
            emotion_params = self.config_manager.get_emotion_params(emotion, 1.0)
            
            # Synthesize audio
            async for tts_result in self.tts.synthesize(
                text, voice_config.voice_id, emotion_params, streaming
            ):
                # Convert to base64 for transmission
                from ..utils.audio import numpy_to_base64_pcm16
                audio_array = np.frombuffer(tts_result.audio_data, dtype=np.int16).astype(np.float32) / 32768.0
                audio_b64 = numpy_to_base64_pcm16(audio_array)
                
                yield TTSMessage(
                    audio=audio_b64,
                    final=False  # Will be set to True for last chunk
                )
                
        except Exception as e:
            logger.error(f"Speech synthesis failed: {e}")
            raise
            
    async def synthesize_wav(self, text: str, emotion: str, voice_id: Optional[str] = None) -> bytes:
        """Synthesize speech and return WAV file bytes."""
        if not self._config_loaded:
            raise RuntimeError("Pipeline config not loaded")
            
        # Lazy load TTS
        if not await self._ensure_tts_loaded():
            raise RuntimeError("Failed to load TTS model")
            
        try:
            # Get voice and emotion parameters
            voice_config = self.config_manager.get_voice(voice_id)
            emotion_params = self.config_manager.get_emotion_params(emotion, 1.0)
            
            # Synthesize WAV
            wav_bytes = await self.tts.synthesize_wav(text, voice_config.voice_id, emotion_params)
            
            return wav_bytes
            
        except Exception as e:
            logger.error(f"WAV synthesis failed: {e}")
            raise
            
    async def _process_emotion_recognition(self) -> None:
        """Process accumulated audio for emotion recognition."""
        if not self._accumulated_audio:
            logger.debug("🎭 No accumulated audio for emotion recognition")
            return
            
        try:
            logger.debug(f"🎭 Processing emotion recognition on {len(self._accumulated_audio)} audio chunks")
            
            # Combine accumulated audio chunks
            combined_audio = b''.join(chunk.data for chunk in self._accumulated_audio)
            audio_array = np.frombuffer(combined_audio, dtype=np.int16).astype(np.float32) / 32768.0
            
            logger.debug(f"🎭 Combined audio: {len(audio_array)} samples ({len(combined_audio)} bytes)")
            
            # Run emotion recognition
            ser_result = await self.ser.recognize_emotion(audio_array)
            
            if ser_result:
                # Check debouncing
                current_time = int(time.time() * 1000)
                if current_time - self._last_emotion_update >= self._emotion_debounce_ms:
                    # Validate emotion
                    validated_emotion = self.ser.validate_emotion(
                        ser_result.emotion, 
                        ser_result.confidence
                    )
                    
                    # Update current emotion if changed
                    if validated_emotion != self._current_emotion:
                        self._current_emotion = validated_emotion
                        self._last_emotion_update = current_time
                        
                        logger.info(f"🎭 Emotion updated to: {validated_emotion} (confidence: {ser_result.confidence:.3f})")
                        
            # Clear processed audio (keep some overlap)
            self._accumulated_audio = self._accumulated_audio[-2:]  # Keep last 2 chunks
            
        except Exception as e:
            logger.error(f"Emotion recognition processing failed: {e}")
    
    async def _process_emotion_recognition_with_confidence(self) -> Optional[SERResult]:
        """Process accumulated audio for emotion recognition with confidence filtering."""
        if not self._accumulated_audio:
            logger.debug("🎭 No accumulated audio for emotion recognition")
            return None
            
        try:
            logger.debug(f"🎭 Processing emotion recognition on {len(self._accumulated_audio)} audio chunks")
            
            # Combine accumulated audio chunks
            combined_audio = b''.join(chunk.data for chunk in self._accumulated_audio)
            audio_array = np.frombuffer(combined_audio, dtype=np.int16).astype(np.float32) / 32768.0
            
            # Calculate duration for debug
            duration_ms = (len(audio_array) * 1000) // 16000
            logger.info(f"🎭 SER processing: {len(audio_array)} samples, {duration_ms}ms duration")
            
            # Run emotion recognition
            ser_result = await self.ser.recognize_emotion(audio_array)
            
            if ser_result:
                logger.info(f"🎭 SER confidence check: {ser_result.emotion}={ser_result.confidence:.3f}, threshold={self._ser_confidence_threshold}")
                
                # Apply confidence threshold
                if ser_result.confidence >= self._ser_confidence_threshold:
                    # Check debouncing
                    current_time = int(time.time() * 1000)
                    if current_time - self._last_emotion_update >= self._emotion_debounce_ms:
                        # Validate emotion
                        validated_emotion = self.ser.validate_emotion(
                            ser_result.emotion, 
                            ser_result.confidence
                        )
                        
                        # Update current emotion if changed
                        if validated_emotion != self._current_emotion:
                            self._current_emotion = validated_emotion
                            self._last_emotion_update = current_time
                            
                            logger.info(f"🎭 Emotion updated to: {validated_emotion} (confidence: {ser_result.confidence:.3f})")
                            
                        return SERResult(
                            emotion=validated_emotion,
                            confidence=ser_result.confidence
                        )
                    else:
                        logger.debug(f"🎭 Debouncing emotion update (last update {current_time - self._last_emotion_update}ms ago)")
                        return None
                else:
                    logger.info(f"🎭 SER confidence {ser_result.confidence:.3f} below threshold {self._ser_confidence_threshold}, suppressing")
                    return None
            else:
                logger.debug("🎭 No SER result returned")
                return None
                
        except Exception as e:
            logger.error(f"Emotion recognition processing failed: {e}")
            return None
            
    def _is_initialized(self) -> bool:
        """Check if all pipeline components are initialized."""
        return all([
            self._vad_initialized,
            self._asr_initialized, 
            self._ser_initialized,
            self._tts_initialized
        ])
        
    @property
    def current_emotion(self) -> str:
        """Get the current detected emotion."""
        return self._current_emotion
        
    def get_pipeline_stats(self) -> Dict[str, Any]:
        """Get pipeline performance statistics."""
        return {
            "profile": self.profile_name,
            "current_emotion": self._current_emotion,
            "audio_buffer_size": len(self._accumulated_audio),
            "asr_buffer_duration_ms": self.asr.buffer_duration_ms if self.asr else 0,
            "is_speaking": self.vad.is_speaking if self.vad else False,
            "components_initialized": self._is_initialized()
        }
