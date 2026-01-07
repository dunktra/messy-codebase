"""
Real-time WebSocket handler with asyncio.Queue-based producer/consumer pattern.
Implements non-blocking model loading and per-chunk processing.
"""
import asyncio
import json
import base64
import time
import uuid
import logging
import numpy as np
import os
import tempfile
from typing import Optional, Dict, Any
from dataclasses import dataclass
from fastapi import WebSocket, WebSocketDisconnect
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

# Audio processing constants (per user requirements)
MIN_SAMPLES_SER = int(1.5 * 16000)  # 1.5s for SER minimum
MIN_SAMPLES_ASR = 240  # Minimum ASR fragment (15ms @ 16kHz)
ASR_WINDOW_SAMPLES = int(0.3 * 16000)  # 300ms ASR processing window

# Global for audio diagnostics
_last_audio_log = 0.0

# Task monitoring for debugging
async def log_tasks_periodically():
    """Monitor background tasks for debugging consumer issues."""
    while True:
        try:
            tasks = [t for t in asyncio.all_tasks() if not t.done()]
            task_names = []
            for t in tasks:
                name = getattr(t, '_name', None) or getattr(getattr(t, '_coro', None), '__name__', 'unknown')
                task_names.append(name)
            
            logger.info(f"🔍 [TASKS] alive_tasks={len(tasks)} names={task_names}")
            
            # Also log queue states for active sessions
            connection_count = len(_active_connections)
            logger.info(f"🔍 [SESSIONS] active_connections={connection_count}")
            
        except Exception as e:
            logger.error(f"❌ Task monitoring error: {e}")
            
        await asyncio.sleep(10.0)  # Every 10 seconds

def start_task_monitoring():
    """Start background task monitoring."""
    monitoring_task = asyncio.create_task(log_tasks_periodically())
    monitoring_task.add_done_callback(lambda t: logger.warning("📊 Task monitoring stopped"))
    logger.info("📊 Started task monitoring")

def rms_dbfs(x: np.ndarray) -> float:
    """Calculate RMS in dBFS for audio diagnostics."""
    if x.size == 0: 
        return -120.0
    # Convert int16 to float and calculate RMS
    x_float = x.astype(np.float32) / 32768.0
    rms = np.sqrt(np.mean(x_float**2) + 1e-12)
    return 20 * np.log10(rms)

def debug_audio_probe(pcm_bytes: bytes, sample_rate: int, seq: int):
    """Comprehensive audio probe for debugging inference failures."""
    try:
        # Decode as little-endian int16
        x = np.frombuffer(pcm_bytes, dtype='<i2')
        
        if len(x) == 0:
            logger.error(f"🔍 [AUDIO_PROBE] seq={seq} EMPTY AUDIO - zero samples!")
            return
            
        # Basic stats
        rms = np.sqrt(np.mean(x.astype(np.float64)**2) + 1e-12)
        rms_db = 20 * np.log10(rms / 32768.0 + 1e-12)
        max_amp = np.max(np.abs(x))
        min_val, max_val = np.min(x), np.max(x)
        zero_count = np.count_nonzero(x == 0)
        zero_percent = (zero_count / len(x)) * 100
        
        # Advanced analysis
        mean_val = np.mean(x.astype(np.float64))
        std_val = np.std(x.astype(np.float64))
        
        # Sample distribution check
        first_16 = x[:16].tolist() if len(x) >= 16 else x.tolist()
        last_16 = x[-16:].tolist() if len(x) >= 16 else x.tolist()
        
        # TEST B: First 20 sample values for PCM round-trip verification
        first_20 = x[:20].tolist() if len(x) >= 20 else x.tolist()
        
        # Detect potential issues
        issues = []
        if rms_db < -60:
            issues.append("SILENCE")
        if zero_percent > 80:
            issues.append("MOSTLY_ZEROS")
        if max_amp < 100:
            issues.append("VERY_LOW_AMP")
        if max_amp > 30000:
            issues.append("NEAR_CLIPPING")
        if abs(mean_val) > 1000:
            issues.append("DC_OFFSET")
        if std_val < 10:
            issues.append("LOW_VARIANCE")
        
        logger.info(f"🔍 [AUDIO_PROBE] seq={seq} samples={len(x)} sr={sample_rate}")
        logger.info(f"🔍 [AUDIO_PROBE] rms={rms_db:.1f}dBFS max_amp={max_amp} range=[{min_val}, {max_val}]")
        logger.info(f"🔍 [AUDIO_PROBE] zeros={zero_percent:.1f}% mean={mean_val:.1f} std={std_val:.1f}")
        logger.info(f"🔍 [AUDIO_PROBE] first16={first_16}")
        logger.info(f"🔍 [TEST_B_PCM] First 20 sample values (int16): {first_20}")
        logger.info(f"🔍 [AUDIO_PROBE] last16={last_16}")
        
        if issues:
            logger.warning(f"🚨 [AUDIO_PROBE] ISSUES DETECTED: {', '.join(issues)}")
        else:
            logger.info(f"✅ [AUDIO_PROBE] Audio quality looks good")
            
        # Test float32 conversion
        try:
            float32_audio = x.astype(np.float32) / 32768.0
            float32_rms = np.sqrt(np.mean(float32_audio**2) + 1e-12)
            logger.info(f"🔍 [AUDIO_PROBE] float32_rms={float32_rms:.6f} (should be ~{rms/32768.0:.6f})")
        except Exception as e:
            logger.error(f"🔍 [AUDIO_PROBE] Float32 conversion failed: {e}")
            
    except Exception as e:
        logger.error(f"🔍 [AUDIO_PROBE] seq={seq} PROBE FAILED: {e}")

def log_audio_diagnostics(pcm_bytes: bytes, sample_rate: int, seq: int):
    """Log audio diagnostics once per second for debugging."""
    global _last_audio_log
    now = time.time()
    
    if now - _last_audio_log > 1.0:  # Log once per second
        debug_audio_probe(pcm_bytes, sample_rate, seq)
        _last_audio_log = now

# Global thread pool for blocking model operations
_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="model_")

# Global flags for model loading status
_models_loading = False
_asr_model = None
_ser_model = None
_vad_model = None
_models_ready = {"asr": False, "ser": False, "vad": False}

# Global set to track active WebSocket connections for broadcasting
_active_connections: set[WebSocket] = set()

# Inference counters for debugging
_asr_success_count = 0
_asr_error_count = 0
_ser_success_count = 0
_ser_error_count = 0

# Mock control
ALLOW_MOCKS = os.getenv("ALLOW_MOCKS", "false").lower() == "true"

# Debug controls
BYPASS_VAD = os.getenv("BYPASS_VAD", "true").lower() == "true"  # TEMPORARILY ENABLED FOR DEBUGGING
FORCE_VAD_SPEECH = os.getenv("FORCE_VAD_SPEECH", "true").lower() == "true"  # Force VAD to always return speech

# ASR quality gating constants - TEMPORARILY RELAXED FOR DEBUGGING
MIN_FINAL_MS = 100  # Temporarily reduced from 200ms to 100ms
MIN_RMS_DBFS = -60  # Temporarily reduced from -45 to -60 dBFS (very permissive)
MIN_CONFIDENCE = 0.1  # Temporarily reduced from 0.3 to 0.1 (very permissive)

# Debug bypass flags
FORCE_ASR = os.getenv("FORCE_ASR", "false").lower() == "true"  # Bypass all gating

# TEST C: Dummy ASR Echo Mode
TEST_C_ECHO = os.getenv("TEST_C_ECHO", "false").lower() == "true"  # Enable dummy ASR echo mode

# 🔧 DEBUG STARTUP LOGGING - Show bypass flag status
logger.info(f"🔧 [STARTUP] BYPASS_VAD={BYPASS_VAD}, FORCE_VAD_SPEECH={FORCE_VAD_SPEECH}, FORCE_ASR={FORCE_ASR}")
logger.info(f"🔧 [STARTUP] TEST_C_ECHO={TEST_C_ECHO} (dummy ASR echo mode)")
logger.info(f"🔧 [STARTUP] Environment: BYPASS_VAD='{os.getenv('BYPASS_VAD', 'NOT_SET')}', FORCE_VAD_SPEECH='{os.getenv('FORCE_VAD_SPEECH', 'NOT_SET')}', FORCE_ASR='{os.getenv('FORCE_ASR', 'NOT_SET')}'")
logger.info(f"🔧 [STARTUP] Quality gating: MIN_RMS_DBFS={MIN_RMS_DBFS}, MIN_FINAL_MS={MIN_FINAL_MS}, MIN_CONFIDENCE={MIN_CONFIDENCE}")
# Audio format enforcement
EXPECTED_SAMPLE_RATE = 16000  # Only accept 16kHz audio
EXPECTED_FORMAT = "PCM16_LE"  # Little-endian 16-bit PCM only

logger.info(f"🔧 [STARTUP] Audio format: EXPECTED_SAMPLE_RATE={EXPECTED_SAMPLE_RATE}, EXPECTED_FORMAT={EXPECTED_FORMAT}")

async def send_error(websocket: WebSocket, error_type: str, message: str):
    """Send error message to client via WebSocket."""
    try:
        error_msg = {
            "type": "error",
            "error_type": error_type,
            "message": message,
            "ts": int(time.time() * 1000)
        }
        await websocket.send_text(json.dumps(error_msg))
        logger.info(f"📤 [ERROR_SENT] {error_type}: {message}")
    except Exception as e:
        logger.error(f"❌ Failed to send error message: {e}")

@dataclass
class AudioChunk:
    """Audio chunk data structure."""
    seq: int
    audio_data: bytes
    sample_rate: int
    timestamp_ms: int
    
@dataclass
class SessionState:
    """Per-session state tracking."""
    connection_id: str
    audio_queue: asyncio.Queue
    processor_task: Optional[asyncio.Task]
    features: Dict[str, Any]
    
    # Event counters
    asr_events_out: int = 0
    ser_events_out: int = 0
    chunks_in: int = 0
    bytes_in: int = 0
    
    # ASR state
    asr_buffer: list = None
    last_asr_emit_time: float = 0
    asr_interval_ms: int = 200  # F7 FIX: Reduce from 300ms to 200ms for more aggressive real-time ASR
    
    # SER optimization - run less frequently
    last_ser_emit_time: float = 0
    ser_interval_ms: int = 1000  # Run SER every 1 second instead of every chunk
    ser_audio_buffer: list = None
    
    # Batch processing - LOWERED for faster processing
    audio_batch: list = None
    batch_size: int = 1  # Process 1 chunk at a time for immediate response
    
    # Enhanced error tracking (per user requirements)
    asr_errors: int = 0
    ser_errors: int = 0
    asr_success: int = 0
    ser_success: int = 0
    
    # Audio quality tracking
    total_samples: int = 0
    silence_chunks_dropped: int = 0
    invalid_chunks_dropped: int = 0
    
    # Client diagnostics tracking
    client_diagnostics: dict = None
    
    def __post_init__(self):
        if self.asr_buffer is None:
            self.asr_buffer = []
        if self.ser_audio_buffer is None:
            self.ser_audio_buffer = []
        if self.audio_batch is None:
            self.audio_batch = []
        if self.client_diagnostics is None:
            self.client_diagnostics = {}
        
        # Initialize timing fields properly for first batch processing
        current_time = time.time() * 1000
        if self.last_asr_emit_time == 0:
            self.last_asr_emit_time = current_time
        if self.last_ser_emit_time == 0:
            self.last_ser_emit_time = current_time
    
    def get_asr_buffer_total_samples(self) -> int:
        """Get total samples in ASR buffer."""
        return sum(len(chunk) if isinstance(chunk, np.ndarray) else 0 for chunk in self.asr_buffer)
    
    def get_ser_buffer_total_samples(self) -> int:
        """Get total samples in SER buffer."""
        return sum(len(chunk) if isinstance(chunk, np.ndarray) else 0 for chunk in self.ser_audio_buffer)
    
    def drain_asr_chunk(self, window_samples: int) -> Optional[np.ndarray]:
        """Extract and remove a window of samples from ASR buffer."""
        if self.get_asr_buffer_total_samples() < window_samples:
            return None
        
        # Combine buffer chunks until we have enough samples
        combined = []
        samples_needed = window_samples
        
        while samples_needed > 0 and self.asr_buffer:
            chunk = self.asr_buffer[0]
            # Enhanced type safety check with logging
            if isinstance(chunk, np.ndarray) and chunk.size > 0:
                if chunk.size <= samples_needed:
                    # Take entire chunk
                    combined.append(chunk)
                    samples_needed -= chunk.size
                    self.asr_buffer.pop(0)
                    logger.debug(f"✅ [ASR_WINDOW] Used entire chunk: {chunk.size} samples")
                else:
                    # Take partial chunk with safe slicing
                    try:
                        partial_chunk = chunk[:samples_needed]
                        remaining_chunk = chunk[samples_needed:]
                        combined.append(partial_chunk)
                        self.asr_buffer[0] = remaining_chunk
                        samples_needed = 0
                        logger.debug(f"✅ [ASR_WINDOW] Used partial chunk: {len(partial_chunk)}/{chunk.size} samples")
                    except Exception as slice_error:
                        logger.error(f"❌ [ASR_WINDOW] Chunk slicing failed: {slice_error}, removing chunk")
                        self.asr_buffer.pop(0)
                        break
            else:
                # Log and remove invalid chunk with details
                chunk_type = type(chunk).__name__
                chunk_info = f"size={chunk.size}" if hasattr(chunk, 'size') else f"len={len(chunk) if hasattr(chunk, '__len__') else 'unknown'}"
                logger.error(f"❌ [ASR_WINDOW] Removing invalid chunk: type={chunk_type}, {chunk_info}")
                self.asr_buffer.pop(0)
        
        if combined:
            return safe_concatenate(combined)  # Function is in same module
        return None
    
    def get_ser_window(self, window_samples: int) -> Optional[np.ndarray]:
        """Get the last N samples from SER buffer without removing them."""
        if self.get_ser_buffer_total_samples() < window_samples:
            return None
        
        # Combine all chunks
        if self.ser_audio_buffer:
            combined = safe_concatenate(self.ser_audio_buffer)  # Function is in same module
            if combined.size >= window_samples:
                return combined[-window_samples:]
        return None

async def load_models_background():
    """Load all models in background without blocking WebSocket accept."""
    global _models_loading, _asr_model, _ser_model, _vad_model, _models_ready
    
    if _models_loading:
        return
        
    _models_loading = True
    logger.info("🚀 Starting background model loading...")
    
    try:
        # Load VAD model
        logger.info("🔧 Loading VAD model...")
        start_time = time.time()
        
        def load_vad():
            global _vad_model
            try:
                import torch
                from silero_vad import load_silero_vad, VADIterator
                
                logger.info("📥 Loading Silero VAD model...")
                model = load_silero_vad()
                logger.info("📥 Creating VAD iterator...")
                vad_iterator = VADIterator(
                    model=model,
                    threshold=0.3,  # Lower threshold for better detection
                    sampling_rate=16000,
                    min_silence_duration_ms=300,  # 300ms segments for streaming
                    speech_pad_ms=30
                )
                logger.info("✅ VAD model and iterator created successfully")
                return {"model": model, "iterator": vad_iterator}
            except ImportError as e:
                logger.warning(f"⚠️ VAD dependencies not available: {e}")
                return None
            except Exception as e:
                logger.error(f"❌ VAD model loading failed: {e}")
                return None
                
        _vad_model = await asyncio.get_event_loop().run_in_executor(_executor, load_vad)
        if _vad_model:
            _models_ready["vad"] = True
            logger.info(f"✅ VAD model loaded successfully in {time.time() - start_time:.2f}s")
        else:
            logger.error("❌ VAD model failed to load")
        
        # Load ASR model
        logger.info("🔧 Loading ASR model...")
        start_time = time.time()
        
        def load_asr():
            global _asr_model
            try:
                import whisper
                
                logger.info("📥 Downloading Whisper model...")
                model = whisper.load_model("small")
                logger.info("✅ Whisper model loaded successfully")
                return {"model": model, "buffer": []}
            except ImportError as e:
                logger.warning(f"⚠️ Whisper not available: {e}")
                return None
            except Exception as e:
                logger.error(f"❌ ASR model loading failed: {e}")
                return None
                
        _asr_model = await asyncio.get_event_loop().run_in_executor(_executor, load_asr)
        if _asr_model:
            _models_ready["asr"] = True
            logger.info(f"✅ ASR model loaded successfully in {time.time() - start_time:.2f}s")
        else:
            logger.error("❌ ASR model failed to load")
        
        # Load SER model
        logger.info("🔧 Loading SER model...")
        start_time = time.time()
        
        def load_ser():
            global _ser_model
            try:
                import torch
                import transformers
                
                # Use a lightweight emotion model
                from transformers import pipeline
                
                logger.info("📥 Loading SER model from transformers...")
                model = pipeline(
                    "audio-classification",
                    model="ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition",
                    device=0 if torch.cuda.is_available() else -1
                )
                logger.info("✅ SER model loaded successfully")
                return {"model": model}
            except ImportError as e:
                logger.warning(f"⚠️ Transformers/torch not available: {e}")
                return None
            except Exception as e:
                logger.error(f"❌ SER model loading failed: {e}")
                return None
                
        _ser_model = await asyncio.get_event_loop().run_in_executor(_executor, load_ser)
        if _ser_model:
            # 🧪 SER HEALTH CHECK - Test with sample audio before marking ready
            try:
                logger.info("🧪 Running SER health check...")
                test_audio = np.random.randn(16000).astype(np.float32) * 0.1  # 1 second of test noise
                
                def test_ser_inference():
                    try:
                        result = _ser_model["model"](test_audio, sampling_rate=16000)
                        if result and len(result) > 0:
                            logger.info(f"🧪 SER health check PASSED: {result[0].get('label', 'unknown')}")
                            return True
                        else:
                            logger.error("🧪 SER health check FAILED: No result returned")
                            return False
                    except Exception as test_error:
                        logger.error(f"🧪 SER health check FAILED: {test_error}")
                        return False
                
                health_ok = await asyncio.get_event_loop().run_in_executor(_executor, test_ser_inference)
                
                if health_ok:
                    _models_ready["ser"] = True
                    logger.info(f"✅ SER model loaded and health-checked successfully in {time.time() - start_time:.2f}s")
                else:
                    _models_ready["ser"] = False
                    logger.error("❌ SER model loaded but failed health check - marking as NOT READY")
                    
            except Exception as health_error:
                logger.error(f"❌ SER health check error: {health_error}")
                _models_ready["ser"] = False
        else:
            _models_ready["ser"] = False
            logger.error("❌ SER model failed to load")
            
        logger.info(f"🎉 Model loading completed - VAD: {_models_ready['vad']}, ASR: {_models_ready['asr']}, SER: {_models_ready['ser']}")
        
        # Log individual model status for monitoring
        logger.info(f"ASR model loaded: {_models_ready['asr']}")
        logger.info(f"SER model loaded: {_models_ready['ser']}")
        logger.info(f"VAD model loaded: {_models_ready['vad']}")
        
        # Broadcast model readiness to all connected clients
        await broadcast_model_status()
        
    except Exception as e:
        logger.error(f"❌ Background model loading failed: {e}")
    finally:
        _models_loading = False

async def process_vad(audio_data: np.ndarray) -> tuple[bool, float]:
    """Process VAD on audio data."""
    try:
        if not _models_ready["vad"] or _vad_model is None:
            return True, 1.0  # Assume speech if model not ready
            
        # VAD expects 512 samples for 16kHz
        required_samples = 512
        max_prob = 0.0
        is_speech = False
        
        # Process in 512-sample chunks
        for i in range(0, len(audio_data), required_samples):
            chunk = audio_data[i:i+required_samples]
            
            if len(chunk) < required_samples:
                # Pad last chunk
                padded = np.zeros(required_samples, dtype=np.float32)
                padded[:len(chunk)] = chunk
                chunk = padded
                
            import torch
            chunk_tensor = torch.from_numpy(chunk)
            
            def vad_chunk():
                speech_dict = _vad_model["iterator"](chunk_tensor)
                if speech_dict is not None:
                    return speech_dict.get('speech', False), speech_dict.get('speech_prob', 0.0)
                return False, 0.0
                
            chunk_is_speech, chunk_prob = await asyncio.get_event_loop().run_in_executor(_executor, vad_chunk)
            
            max_prob = max(max_prob, chunk_prob)
            if chunk_is_speech:
                is_speech = True
                
        return is_speech, max_prob
        
    except Exception as e:
        logger.error(f"❌ VAD processing error: {e}")
        return True, 1.0  # Assume speech on error

async def process_asr_partial(session: SessionState, audio_data: np.ndarray, force_emit: bool = False) -> Optional[str]:
    """Process ASR for partial results with quality gating."""
    try:
        # TEST C: Dummy ASR Echo Mode - Bypass real models and return echo
        if TEST_C_ECHO:
            # Calculate stats from the actual audio buffer
            chunk_length = len(audio_data)
            avg_amplitude = np.mean(np.abs(audio_data)) if len(audio_data) > 0 else 0.0
            rms = np.sqrt(np.mean(audio_data**2)) if len(audio_data) > 0 else 0.0
            rms_dbfs = 20 * np.log10(rms + 1e-12)
            
            echo_text = f"[chunk length={chunk_length}, avgAmplitude={avg_amplitude:.3f}, rms={rms_dbfs:.1f}dBFS]"
            logger.info(f"🔍 [TEST_C_ECHO] Returning echo: {echo_text}")
            
            # Return the echo text - this will bypass all real model processing
            return echo_text
        
        if not _models_ready["asr"] or _asr_model is None:
            # Never return mocks - let higher level handle this
            return None
            
        # Add to ASR buffer with type validation
        if isinstance(audio_data, np.ndarray) and audio_data.size > 0:
            session.asr_buffer.append(audio_data)
            logger.debug(f"✅ [ASR_BUFFER] Added {len(audio_data)} samples to ASR buffer")
        else:
            logger.error(f"❌ [ASR_BUFFER] Invalid audio_data type: {type(audio_data)}, skipping")
            return None
        
        # Combine recent audio (keep last 3 seconds)
        max_samples = 16000 * 3  # 3 seconds at 16kHz
        combined_audio = safe_concatenate(session.asr_buffer)
        if len(combined_audio) > max_samples:
            combined_audio = combined_audio[-max_samples:]
            
        # Calculate audio duration in milliseconds
        duration_ms = (len(combined_audio) / 16000) * 1000
        
        # F7 FIX: Lower minimum audio duration for more responsive streaming ASR
        if not force_emit and duration_ms < 500:  # F7 FIX: Reduce from 800ms to 500ms
            logger.debug(f"🎙️ [ASR_BUFFER] Buffering audio: {duration_ms:.0f}ms < 500ms (not forced)")
            return None
        
        # Process with whisper
        def transcribe():
            try:
                # 🔍 MODEL INVOCATION LOGGING - Log before calling ASR
                logger.info(f"🎙️ [ASR_INVOKE] Starting Whisper transcription - samples={len(combined_audio)} dur={duration_ms:.0f}ms")
                start_time = time.time()
                
                # Faster Whisper settings for real-time performance
                result = _asr_model["model"].transcribe(
                    combined_audio,
                    language="en",
                    task="transcribe",
                    condition_on_previous_text=False,  # Important for streaming
                    temperature=0.0,
                    compression_ratio_threshold=2.4,
                    no_speech_threshold=0.55,  # Higher threshold to avoid hallucinations
                    logprob_threshold=-1.0,
                    without_timestamps=True,  # Faster without timestamps
                    beam_size=1,  # Much faster with beam_size=1
                    patience=1,  # Lower patience for speed
                    length_penalty=1.0
                )
                
                exec_time = time.time() - start_time
                logger.info(f"🎙️ [ASR_COMPLETE] Whisper completed in {exec_time:.2f}s")
                
                # Extract confidence if available
                text = result.get("text", "").strip()
                segments = result.get("segments", [])
                avg_confidence = 0.0
                
                if segments:
                    confidences = [seg.get("avg_logprob", 0.0) for seg in segments]
                    # Convert log probability to confidence (roughly)
                    avg_confidence = np.exp(np.mean(confidences)) if confidences else 0.0
                
                return {"text": text, "confidence": avg_confidence}
            except Exception as e:
                logger.error(f"❌ ASR transcription error: {e}")
                return None
                
        result = await asyncio.get_event_loop().run_in_executor(_executor, transcribe)
        
        if not result:
            return None
            
        text = result.get("text", "")
        confidence = result.get("confidence", 0.0)
        
        if not text:
            return None
            
        # 🔧 ASR QUALITY GATING - Apply validation for partial results
        is_valid, reason = validate_asr_quality(combined_audio, text, duration_ms)
        
        if not is_valid:
            logger.info(f"🔧 [ASR_GATING] Partial result rejected: {reason} | text='{text}' dur={duration_ms:.0f}ms conf={confidence:.3f}")
            # Send diagnostic to client
            global _asr_error_count
            _asr_error_count += 1
            return None
            
        # Additional confidence check
        if confidence < MIN_CONFIDENCE:
            reason = f"Low confidence: {confidence:.3f} < {MIN_CONFIDENCE}"
            logger.info(f"🔧 [ASR_GATING] Partial result rejected: {reason} | text='{text}'")
            _asr_error_count += 1
            return None
            
        logger.info(f"✅ [ASR_GATING] Partial result accepted: '{text}' dur={duration_ms:.0f}ms conf={confidence:.3f}")
        return text
        
    except Exception as e:
        logger.error(f"❌ ASR partial processing error: {e}")
        return None

async def process_asr_final(session: SessionState) -> Optional[str]:
    """Process final ASR result with quality gating."""
    try:
        if not session.asr_buffer:
            return None
            
        if not _models_ready["asr"] or _asr_model is None:
            # Never return mocks - let higher level handle this  
            return None
            
        # Process full buffer with safe concatenation
        combined_audio = safe_concatenate(session.asr_buffer)
        
        # Calculate total duration for quality gating
        duration_ms = (len(combined_audio) / 16000) * 1000
        
        def transcribe_final():
            try:
                # 🔍 MODEL INVOCATION LOGGING - Log before calling final ASR
                logger.info(f"🎙️ [ASR_FINAL_INVOKE] Starting final Whisper transcription - samples={len(combined_audio)} dur={duration_ms:.0f}ms")
                start_time = time.time()
                
                result = _asr_model["model"].transcribe(
                    combined_audio,
                    language="en",
                    task="transcribe",
                    temperature=0.0,
                    beam_size=5
                )
                
                exec_time = time.time() - start_time
                logger.info(f"🎙️ [ASR_FINAL_COMPLETE] Final Whisper completed in {exec_time:.2f}s")
                
                # Extract confidence from segments
                text = result.get("text", "").strip()
                segments = result.get("segments", [])
                avg_confidence = 0.0
                
                if segments:
                    confidences = [seg.get("avg_logprob", 0.0) for seg in segments]
                    # Convert log probability to confidence (roughly)
                    avg_confidence = np.exp(np.mean(confidences)) if confidences else 0.0
                
                return {"text": text, "confidence": avg_confidence}
            except Exception as e:
                logger.error(f"❌ Final ASR transcription error: {e}")
                return None
                
        result = await asyncio.get_event_loop().run_in_executor(_executor, transcribe_final)
        
        if not result:
            # Clear buffer after processing
            session.asr_buffer.clear()
            return None
            
        text = result.get("text", "")
        confidence = result.get("confidence", 0.0)
        
        if not text:
            # Clear buffer after processing
            session.asr_buffer.clear()
            return None
            
        # 🔧 ASR QUALITY GATING - Apply strict validation for final results
        is_valid, reason = validate_asr_quality(combined_audio, text, duration_ms)
        
        if not is_valid:
            logger.info(f"🔧 [ASR_GATING] Final result rejected: {reason} | text='{text}' dur={duration_ms:.0f}ms conf={confidence:.3f}")
            # Clear buffer after processing
            session.asr_buffer.clear()
            return None
            
        # Additional confidence check for final results
        if confidence < MIN_CONFIDENCE:
            logger.info(f"🔧 [ASR_GATING] Final result rejected: low confidence {confidence:.3f} < {MIN_CONFIDENCE} | text='{text}'")
            # Clear buffer after processing
            session.asr_buffer.clear()
            return None
            
        logger.info(f"✅ [ASR_GATING] Final result accepted: '{text}' dur={duration_ms:.0f}ms conf={confidence:.3f}")
        
        # Clear buffer after final processing
        session.asr_buffer.clear()
        
        return text
        
    except Exception as e:
        logger.error(f"❌ ASR final processing error: {e}")
        return None

def decode_pcm16_le(audio_bytes: bytes) -> np.ndarray:
    """Decode PCM16 little-endian bytes to float32 audio with validation."""
    try:
        if len(audio_bytes) % 2 != 0:
            raise ValueError(f"Invalid PCM16 length: {len(audio_bytes)} (must be even)")
        
        if len(audio_bytes) == 0:
            raise ValueError("Empty audio bytes")
        
        # Explicit little-endian int16 decoding
        pcm_int16 = np.frombuffer(audio_bytes, dtype='<i2')  # '<' = little-endian, 'i2' = int16
        
        # Validate decoded data
        if pcm_int16.size == 0:
            raise ValueError("No samples decoded")
        
        # Convert to float32 [-1.0, 1.0] range
        pcm_float32 = pcm_int16.astype(np.float32) / 32768.0
        
        # Validate conversion
        if np.any(np.isnan(pcm_float32)) or np.any(np.isinf(pcm_float32)):
            raise ValueError("Decoded audio contains NaN or infinite values")
        
        # 🔍 ENHANCED DECODE VERIFICATION - Log decode results for first few calls
        first_8_int16 = pcm_int16[:8].tolist() if len(pcm_int16) >= 8 else pcm_int16.tolist()
        first_8_float32 = pcm_float32[:8].tolist() if len(pcm_float32) >= 8 else pcm_float32.tolist()
        rms_db = rms_dbfs(pcm_int16)
        
        # Log every decode for debugging (can be reduced later)
        logger.info(f"🔍 [PCM_DECODE] bytes={len(audio_bytes)} samples={len(pcm_int16)} "
                   f"rms_dbfs={rms_db:.1f} int16_first8={first_8_int16} float32_first8={[f'{x:.4f}' for x in first_8_float32]}")
        
        return pcm_float32
        
    except Exception as e:
        logger.error(f"❌ [PCM_DECODE] Error decoding PCM16 LE: {e}")
        raise

def safe_concatenate(audio_segments: list) -> np.ndarray:
    """Safely concatenate audio segments with different shapes."""
    if not audio_segments:
        return np.array([], dtype=np.float32)
    
    if len(audio_segments) == 1:
        segment = audio_segments[0]
        # Ensure 1D
        if len(segment.shape) > 1:
            return segment.mean(axis=-1) if segment.shape[-1] > 1 else segment.flatten()
        return segment.astype(np.float32)
    
    # Process each segment to ensure consistent shape
    processed_segments = []
    
    for i, segment in enumerate(audio_segments):
        try:
            # Enhanced validation for unexpected data types
            if isinstance(segment, (str, bytes)):
                logger.error(f"❌ [SAFE_CONCAT] Found string/bytes in audio buffer at index {i}: type={type(segment)}, this should never happen!")
                continue
            
            # Convert to numpy if it isn't already
            if not isinstance(segment, np.ndarray):
                try:
                    segment = np.array(segment, dtype=np.float32)
                except Exception as convert_error:
                    logger.error(f"❌ [SAFE_CONCAT] Failed to convert segment {i} to numpy: {convert_error}")
                    continue
            
            # Handle different input types
            if segment.dtype == np.int16:
                segment = segment.astype(np.float32) / 32768.0
            elif segment.dtype not in [np.float32, np.float64]:
                segment = segment.astype(np.float32)
            
            # Ensure float32
            segment = segment.astype(np.float32)
            
            # Handle multi-dimensional arrays
            if len(segment.shape) == 0:
                # Scalar - skip
                logger.warning(f"⚠️ [SAFE_CONCAT] Skipping scalar segment {i}")
                continue
            elif len(segment.shape) == 1:
                # Already 1D - good
                pass
            elif len(segment.shape) == 2:
                # 2D - flatten to 1D
                if segment.shape[0] == 1:
                    # Shape like (1, N) -> (N,)
                    segment = segment.flatten()
                elif segment.shape[1] == 1:
                    # Shape like (N, 1) -> (N,)
                    segment = segment.flatten()
                else:
                    # Multi-channel - take mean across channels
                    segment = segment.mean(axis=-1)
                    logger.debug(f"🔧 [SAFE_CONCAT] Segment {i}: averaged multi-channel to {segment.shape}")
            else:
                # 3D or higher - flatten
                segment = segment.flatten()
                logger.warning(f"⚠️ [SAFE_CONCAT] Segment {i}: flattened {len(segment.shape)}D to 1D")
            
            # Validate result
            if segment.size == 0:
                logger.warning(f"⚠️ [SAFE_CONCAT] Skipping empty segment {i}")
                continue
                
            # Check for NaN/inf
            if np.any(np.isnan(segment)) or np.any(np.isinf(segment)):
                logger.warning(f"⚠️ [SAFE_CONCAT] Segment {i} contains NaN/inf, replacing with zeros")
                segment = np.nan_to_num(segment, nan=0.0, posinf=0.0, neginf=0.0)
            
            processed_segments.append(segment)
            logger.debug(f"✅ [SAFE_CONCAT] Segment {i}: {segment.shape} dtype={segment.dtype}")
            
        except Exception as e:
            logger.error(f"❌ [SAFE_CONCAT] Error processing segment {i}: {e}")
            continue
    
    # Check if we have any valid segments
    if not processed_segments:
        logger.error("❌ [SAFE_CONCAT] No valid segments to concatenate")
        return np.array([], dtype=np.float32)
    
    try:
        # Final concatenation
        result = np.concatenate(processed_segments)
        logger.debug(f"✅ [SAFE_CONCAT] Successfully concatenated {len(processed_segments)} segments -> {result.shape}")
        return result
        
    except Exception as e:
        logger.error(f"❌ [SAFE_CONCAT] Final concatenation failed: {e}")
        # Fallback: return the largest segment
        largest_segment = max(processed_segments, key=len, default=np.array([], dtype=np.float32))
        logger.warning(f"🔧 [SAFE_CONCAT] Using largest segment as fallback: {largest_segment.shape}")
        return largest_segment

def validate_asr_quality(audio_data: np.ndarray, text: str, duration_ms: float) -> tuple[bool, str]:
    """Validate ASR result quality to prevent premature finalization and hallucinations."""
    
    # 🔧 FORCE_ASR BYPASS - Skip all gating if debug flag is set
    if FORCE_ASR:
        logger.info(f"🔧 [FORCE_ASR] Bypassing all quality checks - text='{text}' dur={duration_ms:.0f}ms")
        return True, "FORCE_ASR bypass enabled"
    
    # Check minimum duration
    pass_duration = duration_ms >= MIN_FINAL_MS
    if not pass_duration:
        reason = f"Duration too short: {duration_ms:.0f}ms < {MIN_FINAL_MS}ms"
        logger.info(f"🔍 [ASR_GATING] REJECT - {reason}")
        return False, reason
    
    # Check minimum RMS level
    if len(audio_data) > 0:
        rms_db = rms_dbfs((audio_data * 32768.0).astype(np.int16))
        pass_rms = rms_db >= MIN_RMS_DBFS
        if not pass_rms:
            reason = f"Audio too quiet: {rms_db:.1f}dBFS < {MIN_RMS_DBFS}dBFS"
            logger.info(f"🔍 [ASR_GATING] REJECT - {reason}")
            return False, reason
    else:
        reason = "Empty audio data"
        logger.info(f"🔍 [ASR_GATING] REJECT - {reason}")
        return False, reason
    
    # Check for common hallucinations (short, low-confidence words)
    if text and len(text.strip()) > 0:
        words = text.strip().split()
        if len(words) == 1 and len(words[0]) <= 4:
            # Single short word is likely a hallucination
            common_hallucinations = {"you", "test", "the", "a", "an", "i", "me", "we", "and", "or", "but", "so", "to", "in", "on", "at", "for", "with", "by"}
            if words[0].lower() in common_hallucinations:
                reason = f"Likely hallucination: '{text}' (single short common word)"
                logger.info(f"🔍 [ASR_GATING] REJECT - {reason}")
                return False, reason
    
    # Check text length - very short texts are often hallucinations
    if len(text.strip()) < 3:
        reason = f"Text too short: '{text}' ({len(text.strip())} chars)"
        logger.info(f"🔍 [ASR_GATING] REJECT - {reason}")
        return False, reason
    
    # Log successful validation
    rms_db = rms_dbfs((audio_data * 32768.0).astype(np.int16))
    logger.info(f"🔍 [ASR_GATING] ACCEPT - text='{text}' dur={duration_ms:.0f}ms rms={rms_db:.1f}dBFS")
    return True, "Quality checks passed"

def ensure_audio_array(pcm: np.ndarray, min_samples=16000) -> np.ndarray:
    """Ensure audio array is valid for SER processing with robust validation."""
    if pcm is None or pcm.size == 0:
        raise ValueError("Empty PCM array")
    
    # Validate dtype
    if pcm.dtype not in [np.int16, np.float32, np.float64]:
        raise ValueError(f"Unexpected dtype {pcm.dtype}, expected int16 or float32")
    
    # Convert to consistent format (float32)
    if pcm.dtype == np.int16:
        pcm = pcm.astype(np.float32) / 32768.0
    elif pcm.dtype == np.float64:
        pcm = pcm.astype(np.float32)
    
    # Ensure 1D array
    if pcm.ndim > 1:
        pcm = pcm.mean(axis=1) if pcm.shape[1] > 1 else pcm.flatten()
    
    # Check for NaN or infinite values
    if np.any(np.isnan(pcm)) or np.any(np.isinf(pcm)):
        raise ValueError("PCM contains NaN or infinite values")
    
    # Pad with zeros if too short
    if pcm.size < min_samples:
        logger.info(f"🔧 [SER_VALIDATION] Padding audio from {pcm.size} to {min_samples} samples")
        pcm = np.pad(pcm, (0, min_samples - pcm.size), mode='constant', constant_values=0)
    
    # Validate RMS to detect silence/noise issues
    rms = np.sqrt(np.mean(pcm**2) + 1e-12)
    rms_db = 20 * np.log10(rms)
    
    if rms_db < -60:
        logger.warning(f"⚠️ [SER_VALIDATION] Very quiet audio: {rms_db:.1f}dBFS")
    
    return pcm

async def process_ser(audio_data: np.ndarray, websocket: WebSocket = None, seq: int = None) -> tuple[Optional[str], float]:
    """Process SER with robust validation and error reporting."""
    global _ser_success_count, _ser_error_count
    
    try:
        if not _models_ready["ser"] or _ser_model is None:
            logger.warning("❌ [SER_INVOKE] SER model not ready")
            return None, 0.0
            
        # 🔧 ROBUST AUDIO VALIDATION AND PREPROCESSING
        try:
            # Input diagnostics
            logger.debug(f"🎭 [SER_INPUT] Raw audio: shape={audio_data.shape}, dtype={audio_data.dtype}, samples={len(audio_data) if audio_data.ndim == 1 else audio_data.size}")
            
            # Convert PCM16 to mono float32 [-1, 1] at 16kHz as user suggested
            if audio_data.dtype == np.int16:
                # Convert to float32 [-1, 1]
                wav = audio_data.astype(np.float32) / 32768.0
            else:
                wav = audio_data.astype(np.float32)
            
            # Ensure mono (mixdown if stereo)
            if wav.ndim > 1:
                wav = np.mean(wav, axis=1)
            
            # Enforce minimum window (1.5 seconds as user suggested)
            MIN_SAMPLES = int(1.5 * 16000)  # 1.5s at 16kHz
            if len(wav) < MIN_SAMPLES:
                logger.info(f"🎭 [SER_SKIP] Not enough audio for SER: {len(wav)} < {MIN_SAMPLES} samples")
                return None, 0.0  # Don't count as error, just not ready
            
            validated_audio = wav
            logger.debug(f"✅ [SER_VALIDATION] Audio preprocessed: {len(validated_audio)} samples, RMS={np.sqrt(np.mean(validated_audio**2)):.4f}")
            
        except Exception as e:
            _ser_error_count += 1
            error_msg = f"SER audio preprocessing failed: {str(e)}"
            logger.error(f"❌ [SER_VALIDATION] {error_msg}")
            
            # Send diagnostic message to client
            if websocket:
                await send_diagnostic(websocket, "error", error_msg, seq)
            return None, 0.0
            
        def recognize_emotion():
            try:
                logger.debug(f"🎭 [SER_EXEC] Starting SER inference on {len(validated_audio)} samples")
                
                # Process with emotion recognition model
                result = _ser_model["model"](validated_audio, sampling_rate=16000)
                
                if result and len(result) > 0:
                    top_result = result[0]
                    emotion = top_result["label"]
                    confidence = top_result["score"]
                    
                    logger.info(f"✅ [SER_EXEC] SER completed: {emotion} (confidence={confidence:.3f})")
                    return emotion, confidence
                else:
                    logger.warning("❌ [SER_EXEC] SER returned empty result")
                    return None, 0.0
                    
            except Exception as e:
                # SAVE FAILING AUDIO FOR DEBUGGING (per user requirements)
                try:
                    session_id = seq if seq else "unknown"
                    fname = os.path.join(tempfile.gettempdir(), f"fail_ser_{session_id}_{uuid.uuid4().hex[:8]}.wav")
                    
                    # Save audio to WAV file for debugging
                    try:
                        import soundfile as sf
                        sf.write(fname, validated_audio, samplerate=16000)
                        logger.error(f"💾 [SER_DEBUG] Saved failing audio to {fname}")
                        
                        # Include buffer summary in error
                        rms = np.sqrt(np.mean(validated_audio**2))
                        length = len(validated_audio)
                        min_val = np.min(validated_audio)
                        max_val = np.max(validated_audio)
                        nonzero_ratio = np.count_nonzero(validated_audio) / len(validated_audio)
                        
                        logger.error(f"🔍 [SER_DEBUG] Buffer summary - len={length}, rms={rms:.6f}, min={min_val:.6f}, max={max_val:.6f}, nonzero={nonzero_ratio:.3f}")
                        
                    except ImportError:
                        logger.warning("⚠️ soundfile not available for audio debugging")
                        # Fallback: save raw numpy data
                        np.save(fname.replace('.wav', '.npy'), validated_audio)
                        logger.error(f"💾 [SER_DEBUG] Saved failing audio as numpy array to {fname.replace('.wav', '.npy')}")
                        
                except Exception as save_error:
                    logger.error(f"❌ Failed to save failing audio: {save_error}")
                
                logger.exception(f"❌ [SER_EXEC] SER model inference error: {e}")
                raise  # Re-raise to be caught by outer try-catch
                
        emotion, confidence = await asyncio.get_event_loop().run_in_executor(_executor, recognize_emotion)
        
        if emotion and confidence > 0.0:
            # Don't increment counter here - let the caller do it when message is sent
            return emotion, confidence
        else:
            return None, 0.0
        
    except Exception as e:
        _ser_error_count += 1
        error_msg = f"SER processing failed: {str(e)}"
        logger.exception(f"❌ [SER_ERROR] {error_msg}")
        
        # Send diagnostic message to client
        if websocket:
            await send_diagnostic(websocket, "error", error_msg, seq)
            
        return None, 0.0

async def send_diagnostic(websocket: WebSocket, level: str, message: str, seq: int = None):
    """Send diagnostic message to client."""
    try:
        diagnostic_msg = {
            "type": "diagnostic",
            "level": level,
            "message": message,
            "ts": int(time.time() * 1000)
        }
        if seq is not None:
            diagnostic_msg["seq"] = seq
            
        await websocket.send_text(json.dumps(diagnostic_msg))
        logger.info(f"📤 [DIAGNOSTIC] Sent {level}: {message}")
    except Exception as e:
        logger.error(f"❌ Failed to send diagnostic message: {e}")

async def process_ser_batch(session: SessionState, websocket: WebSocket):
    """Process SER on batched audio for efficiency."""
    global _ser_success_count, _ser_error_count
    
    try:
        total_samples = session.get_ser_buffer_total_samples()
        logger.info(f"[CANARY] ser_flush_before buffer_segments={len(session.ser_audio_buffer)} total_samples={total_samples}")
        logger.info(f"🎭 [SER_INVOKE] Starting SER processing")
        
        if not session.ser_audio_buffer:
            logger.warning("❌ [SER_INVOKE] No audio in SER buffer")
            return
        
        # F6 FIX: Check minimum buffer size before processing SER
        total_samples = session.get_ser_buffer_total_samples()
        if total_samples < MIN_SAMPLES_SER:
            logger.info(f"🎭 [SER_GATING] SER buffer too small: {total_samples} < {MIN_SAMPLES_SER} (need 1.5s), skipping processing")
            return
            
        # Combine all audio in the SER buffer with safe concatenation
        combined_audio = safe_concatenate(session.ser_audio_buffer)
        
        # Enhanced audio diagnostics for SER input
        logger.info(f"[CANARY] ser_flush_after combined_samples={len(combined_audio)} trigger=batch_processing")
        rms_db = rms_dbfs((combined_audio * 32768.0).astype(np.int16))
        logger.info(f"🎭 [SER_INVOKE] Processing {len(combined_audio)} samples, RMS={rms_db:.1f}dBFS")
        
        # Process SER on the combined audio with enhanced error handling
        emotion, ser_confidence = await process_ser(combined_audio, websocket, session.chunks_in)
        
        if emotion and ser_confidence > 0.3:  # Confidence threshold
            logger.info(f"✅ [SER_SUCCESS] Got emotion: {emotion} (confidence={ser_confidence:.2f})")
            
            # 🔍 ENHANCED SEND LOGGING - Log before sending SER result
            ser_msg = {
                "type": "ser_result",  # Changed to ser_result for clarity
                "emotion": emotion,
                "confidence": float(ser_confidence),
                "ts": int(time.time() * 1000),
                "connection_id": session.connection_id
            }
            
            # Add note if this is a mock result
            if ALLOW_MOCKS and emotion.startswith("dev-mock-"):
                ser_msg["note"] = "mock"
            
            try:
                logger.info(f"📤 [SER_SEND] Sending SER result to {session.connection_id}")
                await websocket.send_text(json.dumps(ser_msg))
                
                # 🔧 COUNTER SYNC - Only increment after successful send
                session.ser_events_out += 1
                _ser_success_count += 1
                logger.info(f"✅ [SER_SENT] SER message delivered, session_events={session.ser_events_out}, global_success={_ser_success_count}")
                
            except Exception as send_error:
                _ser_error_count += 1
                logger.error(f"❌ [SER_SEND_FAILED] Failed to send SER result: {send_error}")
                raise
            
        else:
            logger.warning(f"❌ [SER_LOW_CONF] Emotion rejected: {emotion} (confidence={ser_confidence:.2f} < 0.3)")
            _ser_error_count += 1
        
        # Clear the buffer only after processing (successful or not)
        session.ser_audio_buffer.clear()
        logger.debug(f"🧹 [SER_CLEANUP] Cleared SER buffer after processing")
            
    except Exception as e:
        logger.error(f"❌ SER batch processing error: {e}")
        await send_error(websocket, "ser_batch_error", str(e))

async def process_audio_batch(session: SessionState, websocket: WebSocket):
    """Process a batch of audio chunks for ASR efficiency."""
    try:
        logger.info(f"🔄 [BATCH_START] Processing batch with {len(session.audio_batch)} chunks")
        
        if not session.audio_batch:
            logger.warning("⚠️ [BATCH_START] No chunks in batch, returning")
            return
            
        # Process all chunks in the batch for VAD and ASR
        batch_audio = []
        seq_range = []
        
        for chunk in session.audio_batch:
            try:
                # Convert bytes to float32 audio with enforced PCM16 LE decoding
                audio_float32 = decode_pcm16_le(chunk.audio_data)
                batch_audio.append(audio_float32)
                seq_range.append(chunk.seq)
                
                # 🔍 PER-CHUNK RMS LOGGING - Calculate and log RMS for diagnostics
                audio_int16 = np.frombuffer(chunk.audio_data, dtype='<i2')
                chunk_rms_db = rms_dbfs(audio_int16)
                duration_ms = (len(audio_float32) / 16000) * 1000
                
                logger.info(f"🔍 [CHUNK_RMS] seq={chunk.seq} samples={len(audio_float32)} "
                           f"rms_dbfs={chunk_rms_db:.1f} duration_ms={duration_ms:.1f} bytes={len(chunk.audio_data)}")
                
            except Exception as e:
                logger.error(f"❌ Audio decoding error for seq={chunk.seq}: {e}")
                continue
        
        # Clear the batch after processing
        session.audio_batch.clear()
        
        if not batch_audio:
            return
            
        # Combine all audio for processing with safe concatenation
        combined_audio = safe_concatenate(batch_audio)
        
        # 🔍 ENHANCED AUDIO DIAGNOSTICS - Log detailed batch stats
        rms_db = rms_dbfs((combined_audio * 32768.0).astype(np.int16))
        zero_count = np.count_nonzero(combined_audio == 0.0)
        zero_percent = (zero_count / len(combined_audio)) * 100 if len(combined_audio) > 0 else 0
        first_16 = (combined_audio[:16] * 32768.0).astype(np.int16).tolist()
        
        logger.info(f"🔍 [BATCH_DIAG] samples={len(combined_audio)} seq_range={min(seq_range)}-{max(seq_range)} "
                   f"rms={rms_db:.1f}dBFS zeros={zero_percent:.1f}% first_16={first_16}")
        
        # Check for problematic audio
        if rms_db < -50:
            logger.warning(f"⚠️ BATCH TOO QUIET: {rms_db:.1f}dBFS - likely silence/decoding error!")
        elif zero_percent > 50:
            logger.warning(f"⚠️ BATCH TOO MANY ZEROS: {zero_percent:.1f}% - check audio source!")
        elif rms_db > -10:
            logger.warning(f"⚠️ BATCH TOO LOUD: {rms_db:.1f}dBFS - may clip!")
        
        # Process VAD on combined audio (with bypass options for debugging)
        if BYPASS_VAD:
            logger.info("🔧 [VAD_BYPASS] VAD completely bypassed - forcing speech detection")
            is_speech = True
            vad_confidence = 1.0
        elif FORCE_VAD_SPEECH:
            logger.info("🔧 [VAD_FORCE] VAD forced to return speech - running VAD but ignoring result")
            try:
                if _vad_model and _models_ready["vad"]:
                    actual_speech, actual_confidence = await process_vad(combined_audio)
                    logger.info(f"🔧 [VAD_FORCE] Actual VAD result: speech={actual_speech}, conf={actual_confidence:.3f} (IGNORED)")
                is_speech = True  # Force speech regardless of VAD result
                vad_confidence = 1.0
            except Exception as e:
                logger.error(f"❌ [VAD_FORCE] VAD processing error: {e}")
                is_speech = True
                vad_confidence = 1.0
        else:
            try:
                if _vad_model and _models_ready["vad"]:
                    is_speech, vad_confidence = await process_vad(combined_audio)
                    # 🔍 VAD DECISION LOGGING - Log detailed VAD decision
                    logger.info(f"🔍 [VAD_DECISION] is_speech={is_speech}, confidence={vad_confidence:.3f}, "
                               f"batch_rms={rms_db:.1f}dBFS, samples={len(combined_audio)}")
                else:
                    logger.warning("⚠️ VAD model not ready, assuming speech")
                    is_speech = True
                    vad_confidence = 1.0
                    
                if not is_speech:
                    logger.warning(f"🔍 [VAD_REJECT] No speech detected - batch rejected by VAD "
                                 f"(conf={vad_confidence:.3f}, rms={rms_db:.1f}dBFS)")
                    return
                    
            except Exception as e:
                logger.error(f"❌ Batch VAD error: {e}")
                # Continue processing even if VAD fails
                is_speech = True
                vad_confidence = 1.0
        
        # Process ASR on combined audio (only if enabled)
        if session.features.get("asr", False):
            try:
                logger.info(f"🎙️ [ASR_CALL] ASR is enabled, about to call process_asr_partial with {len(combined_audio)} samples")
                logger.info(f"🎙️ [ASR_CALL] Models ready: ASR={_models_ready.get('asr', False)}, model_exists={_asr_model is not None}")
                
                # Calculate time since last ASR for forcing emission
                current_time = time.time() * 1000
                time_since_last_asr = current_time - session.last_asr_emit_time
                
                # Force ASR processing during streaming (not just buffering)
                if time_since_last_asr >= session.asr_interval_ms:
                    logger.info(f"🎙️ [ASR_FORCE_EMIT] Time interval reached: {time_since_last_asr:.0f}ms >= {session.asr_interval_ms}ms")
                    logger.info(f"🎙️ [ASR_INVOKE] CALLING process_asr_partial with force_emit=True")
                    partial_text = await process_asr_partial(session, combined_audio, force_emit=True)
                else:
                    logger.info(f"🎙️ [ASR_INVOKE] CALLING process_asr_partial with force_emit=False")
                    partial_text = await process_asr_partial(session, combined_audio, force_emit=False)
                    
                logger.info(f"🎙️ [ASR_RESULT] process_asr_partial RETURNED: '{partial_text}'")
                
                if partial_text:
                    # 🔧 COUNTER SYNC - Only increment counters when message is actually sent
                    asr_msg = {
                        "type": "asr_interim",
                        "text": partial_text,
                        "partial": True,
                        "ts": int(time.time() * 1000)
                    }
                    
                    try:
                        await websocket.send_text(json.dumps(asr_msg))
                        # Only increment counters after successful send
                        session.asr_events_out += 1
                        global _asr_success_count
                        _asr_success_count += 1
                        session.last_asr_emit_time = time.time() * 1000
                        
                        logger.info(f"📤 ASR(interim)#{session.asr_events_out}: \"{partial_text[:50]}...\" [SUCCESS_COUNT: {_asr_success_count}]")
                        
                    except Exception as send_error:
                        global _asr_error_count
                        _asr_error_count += 1
                        logger.error(f"❌ Failed to send ASR interim result: {send_error}")
                        raise
                        
            except Exception as e:
                logger.error(f"❌ Batch ASR processing error: {e}")
                await send_error(websocket, "asr_batch_error", str(e))
        else:
            logger.debug(f"🔇 [ASR_SKIP] ASR disabled in session features: {session.features}")
            
    except Exception as e:
        logger.error(f"❌ Audio batch processing error: {e}")
        await send_error(websocket, "audio_batch_error", str(e))

async def broadcast_model_status():
    """Broadcast model status to all active connections."""
    if not _active_connections:
        return
        
    status_msg = {
        "type": "status",
        "message": "models ready" if all(_models_ready.values()) else "models not ready",
        "details": _models_ready.copy(),
        "ts": int(time.time() * 1000)
    }
    
    # Send to all active connections
    disconnected = set()
    for websocket in _active_connections:
        try:
            await websocket.send_text(json.dumps(status_msg))
        except Exception as e:
            logger.warning(f"Failed to send model status to connection: {e}")
            disconnected.add(websocket)
    
    # Remove disconnected connections
    _active_connections.difference_update(disconnected)
    
    logger.info(f"📤 Model status broadcast sent to {len(_active_connections)} connections")

async def audio_processor_task(session: SessionState, websocket: WebSocket):
    """Background task to process audio queue with comprehensive monitoring."""
    task_id = f"audio_processor_{session.connection_id[:8]}"
    logger.info(f"🎙️ [CONSUMER] Starting {task_id} | queue_id={id(session.audio_queue)}")
    logger.info(f"🔧 [CONSUMER] Bypass flags active: BYPASS_VAD={BYPASS_VAD}, FORCE_ASR={FORCE_ASR}")
    
    chunks_processed = 0
    batches_processed = 0
    
    def log_consumer_exception(exc):
        logger.exception(f"❌ [CONSUMER] {task_id} FATAL EXCEPTION - consumer died: {exc}")
    
    try:
        while True:
            try:
                # Get audio chunk from queue (timeout to allow cleanup)
                chunk = await asyncio.wait_for(session.audio_queue.get(), timeout=1.0)
                
                if chunk is None:  # Shutdown signal
                    logger.info(f"🎙️ [CONSUMER] {task_id} received shutdown signal")
                    break
                
                chunks_processed += 1
                logger.info(f"🔍 [CONSUMER] {task_id} got chunk seq={chunk.seq}, total_processed={chunks_processed}")
                
                # 🔍 ENHANCED CHUNK PROCESSING - Wrap with comprehensive exception logging
                try:
                    logger.info(f"🔍 [CONSUMER] {task_id} processing chunk seq={chunk.seq}")
                    
                    # Add chunk to batch for more efficient processing
                    session.audio_batch.append(chunk)
                    logger.info(f"🔍 [CONSUMER] {task_id} added to batch - batch_size={len(session.audio_batch)}/{session.batch_size}")
                    
                    current_time = time.time() * 1000
                    
                    # Process batch based on time interval for streaming ASR (300ms)
                    time_since_last_asr = current_time - session.last_asr_emit_time
                    has_audio_to_process = len(session.audio_batch) > 0
                    
                    should_process_batch = (
                        len(session.audio_batch) >= session.batch_size or
                        (has_audio_to_process and time_since_last_asr >= session.asr_interval_ms)  # Force processing every 300ms
                    )
                    
                    # 🔍 CRITICAL BATCH LOGGING - Always log batch processing decision
                    logger.info(f"🔍 [BATCH_DECISION] {task_id} batch_len={len(session.audio_batch)} "
                               f"batch_size={session.batch_size} time_diff={time_since_last_asr:.0f}ms "
                               f"asr_interval={session.asr_interval_ms}ms should_process={should_process_batch}")
                    
                    # 🔍 FEATURE CHECK LOGGING - Log session features before processing
                    logger.info(f"🔍 [FEATURE_CHECK] ASR enabled: {session.features.get('asr', False)}, "
                               f"SER enabled: {session.features.get('ser', False)}")
                    
                    if should_process_batch:
                        batches_processed += 1
                        logger.info(f"🔄 [CONSUMER] {task_id} processing batch #{batches_processed}")
                        try:
                            logger.info(f"🔍 [BATCH_CALL] Calling process_audio_batch...")
                            await process_audio_batch(session, websocket)
                            logger.info(f"✅ [CONSUMER] {task_id} completed batch #{batches_processed}")
                        except Exception as batch_error:
                            logger.exception(f"❌ [CONSUMER_BATCH_ERROR] {task_id} batch processing CRASHED: {batch_error}")
                            logger.error(f"❌ [CONSUMER_BATCH_ERROR] Exception type: {type(batch_error).__name__}")
                            logger.error(f"❌ [CONSUMER_BATCH_ERROR] Exception args: {batch_error.args}")
                            # Clear batch to prevent stuck state
                            session.audio_batch.clear()
                            # Send error to client
                            try:
                                await send_error(websocket, "batch_processing_crash", f"Batch processing crashed: {str(batch_error)}")
                            except:
                                pass  # Don't crash on error sending
                    
                    # F6 FIX: Accumulate audio for SER continuously (not just when processing)
                    if session.features.get("ser", False):
                        try:
                            # F6 FIX: Always add current chunk to SER buffer for accumulation
                            audio_float32 = decode_pcm16_le(chunk.audio_data)
                            session.ser_audio_buffer.append(audio_float32)
                            logger.info(f"[CANARY] append seq={chunk.seq} len_samples={len(audio_float32)}")
                            
                            # Log audio accumulation
                            total_samples = session.get_ser_buffer_total_samples()
                            logger.debug(f"🎭 [SER_ACCUMULATE] Added chunk, total SER buffer: {total_samples} samples")
                            
                            # Process SER less frequently (every 1 second) but only if we have enough data
                            if current_time - session.last_ser_emit_time >= session.ser_interval_ms:
                                logger.info(f"🎭 [SER_TRIGGER] SER processing triggered after {current_time - session.last_ser_emit_time:.0f}ms")
                                
                                # Log SER audio quality using int16 for RMS calculation
                                audio_int16 = np.frombuffer(chunk.audio_data, dtype='<i2')
                                db = rms_dbfs(audio_int16)
                                logger.info(f"🎭 [SER_AUDIO] Current chunk: {db:.1f}dBFS, {len(audio_int16)} samples, total buffer: {total_samples}")
                                
                                logger.info(f"🎭 [SER_CALL] Calling process_ser_batch...")
                                await process_ser_batch(session, websocket)
                                session.last_ser_emit_time = current_time
                                logger.info(f"✅ [SER_COMPLETE] SER batch processing completed")
                        except Exception as ser_error:
                            logger.exception(f"❌ [CONSUMER_SER_ERROR] SER processing CRASHED: {ser_error}")
                            logger.error(f"❌ [CONSUMER_SER_ERROR] Exception type: {type(ser_error).__name__}")
                
                except Exception as chunk_error:
                    logger.exception(f"❌ [CONSUMER_CHUNK_ERROR] {task_id} chunk processing CRASHED for seq={chunk.seq if chunk else 'unknown'}")
                    logger.error(f"❌ [CONSUMER_CHUNK_ERROR] Exception type: {type(chunk_error).__name__}")
                    logger.error(f"❌ [CONSUMER_CHUNK_ERROR] Exception args: {chunk_error.args}")
                    # Send error to client but continue processing
                    try:
                        await send_error(websocket, "chunk_processing_crash", f"Chunk processing crashed: {str(chunk_error)}")
                    except:
                        pass  # Don't crash on error sending
                
                # Mark task as done
                session.audio_queue.task_done()
                
            except asyncio.TimeoutError:
                # Normal timeout, continue loop - log queue state
                if chunks_processed % 50 == 0:  # Log occasionally to avoid spam
                    logger.debug(f"🕐 [CONSUMER] {task_id} timeout (normal), queue_size={session.audio_queue.qsize()}")
                continue
                
            except Exception as e:
                logger.error(f"❌ [CONSUMER] {task_id} processing error: {e}")
                log_consumer_exception(e)
                await send_error(websocket, "processor_error", str(e))
                
    except asyncio.CancelledError:
        logger.info(f"🔚 [CONSUMER] {task_id} cancelled (normal shutdown)")
        raise
    except Exception as e:
        logger.error(f"❌ [CONSUMER] {task_id} FATAL: task failed")
        log_consumer_exception(e)
    finally:
        logger.info(f"🔚 [CONSUMER] {task_id} stopped | processed_chunks={chunks_processed}, batches={batches_processed}")

async def send_error(websocket: WebSocket, code: str, message: str):
    """Send error message without closing the socket."""
    try:
        error_msg = {
            "type": "error",
            "code": code,
            "message": message,
            "ts": int(time.time() * 1000)
        }
        await websocket.send_text(json.dumps(error_msg))
        logger.error(f"📤 Error sent: {code} - {message}")
    except Exception as e:
        logger.error(f"❌ Failed to send error message: {e}")

async def handle_websocket_connection(websocket: WebSocket, token: Optional[str] = None, profile: str = "cpu"):
    """Handle WebSocket connection with queue-based processing."""
    
    # 🔍 CONNECTION DEBUGGING - Log function entry
    logger.info(f"🔍 [CONNECTION] handle_websocket_connection called with token={token}, profile={profile}")
    
    # Models should already be loading from server startup, but double-check
    if not _models_loading and not any(_models_ready.values()):
        logger.info("🔄 Models not yet started, triggering background loading...")
        asyncio.create_task(load_models_background())
    
    # Accept connection immediately without waiting for models
    try:
        logger.info(f"🔍 [CONNECTION] About to accept WebSocket connection...")
        await websocket.accept()
        connection_id = str(uuid.uuid4())
        logger.info(f"✅ [CONNECTION] WebSocket accepted and connected: {connection_id}")
        
        # Register connection for broadcasting
        _active_connections.add(websocket)
        
        # Initialize session state with bounded queue for backpressure
        session = SessionState(
            connection_id=connection_id,
            audio_queue=asyncio.Queue(maxsize=50),  # Reduced to 50 chunks (1 second) for aggressive backpressure
            processor_task=None,
            features={}
        )
        
        # Wait for start handshake
        try:
            data = await asyncio.wait_for(websocket.receive_text(), timeout=5.0)
            start_msg = json.loads(data)
            
            # Validate start handshake
            if start_msg.get("type") != "start":
                await send_error(websocket, "invalid_handshake", "Expected start message")
                return
                
            # Extract feature flags from start message - Support multiple envelope formats
            features = start_msg.get("features", {})
            config = start_msg.get("config", {})
            
            # Normalize feature flags: support both direct fields and nested features object
            enable_asr = start_msg.get("enable_asr", start_msg.get("asr", features.get("asr", False)))
            enable_ser = start_msg.get("enable_ser", start_msg.get("ser", features.get("ser", False))) 
            enable_vad = start_msg.get("enable_vad", start_msg.get("vad", features.get("vad", True)))
            sample_rate = start_msg.get("sampleRate", start_msg.get("sample_rate", 16000))
            interim = start_msg.get("interim", config.get("asr_emit_partials", True))
            
            # 🔍 HANDSHAKE DEBUGGING - Log raw start message
            logger.info(f"🔍 [HANDSHAKE_RAW] Received start message: {json.dumps(start_msg, default=str)}")
            logger.info(f"🔍 [HANDSHAKE_PARSE] enable_asr={enable_asr} (type: {type(enable_asr)})")
            logger.info(f"🔍 [HANDSHAKE_PARSE] enable_ser={enable_ser} (type: {type(enable_ser)})")
            logger.info(f"🔍 [HANDSHAKE_PARSE] enable_vad={enable_vad} (type: {type(enable_vad)})")
            logger.info(f"🔍 [HANDSHAKE_PARSE] sampleRate={sample_rate} (type: {type(sample_rate)})")
            logger.info(f"🔍 [HANDSHAKE_PARSE] interim={interim} (type: {type(interim)})")
            
            # Set session features based on client request
            session.features = {
                "asr": enable_asr,
                "ser": enable_ser,
                "vad": enable_vad,
                "sampleRate": sample_rate,
                "interim": interim
            }
            
            logger.info(f"📋 [HANDSHAKE_SET] Session features configured: {session.features}")
            
            # 🔍 HANDSHAKE VERIFICATION - Send acknowledgment back to client
            handshake_ack = {
                "type": "handshake_ack",
                "features_enabled": session.features.copy(),
                "models_ready": _models_ready.copy(),
                "server_config": {
                    "expected_sample_rate": EXPECTED_SAMPLE_RATE,
                    "expected_format": EXPECTED_FORMAT,
                    "queue_max_size": session.audio_queue.maxsize
                },
                "ts": int(time.time() * 1000)
            }
            
            await websocket.send_text(json.dumps(handshake_ack))
            logger.info(f"📤 [HANDSHAKE_ACK] Sent acknowledgment: {handshake_ack}")
            
        except asyncio.TimeoutError:
            await send_error(websocket, "handshake_timeout", "Start handshake not received within 5s")
            return
        except json.JSONDecodeError as e:
            await send_error(websocket, "json_error", f"Invalid JSON: {e}")
            return
        
        # Start background audio processor with exception monitoring
        session.processor_task = asyncio.create_task(audio_processor_task(session, websocket))
        session.processor_task.set_name(f"audio_processor_{session.connection_id[:8]}")
        
        def processor_done_callback(task):
            try:
                task.result()  # This will raise the exception if the task failed
            except asyncio.CancelledError:
                logger.debug(f"🔚 [CONSUMER] processor task cancelled (normal)")
            except Exception as e:
                logger.exception(f"❌ [CONSUMER] processor task failed with uncaught exception: {e}")
        
        session.processor_task.add_done_callback(processor_done_callback)
        logger.info(f"🚀 [CONSUMER] Started processor task for {session.connection_id}")
        
        # Start heartbeat
        heartbeat_task = asyncio.create_task(send_heartbeat(websocket, session))
        
        # Main message loop with defensive parsing
        try:
            while True:
                # Step 1: Get raw message data
                raw_data = await websocket.receive_text()
                
                # Step 2: Defensive JSON parsing (F2 FIX - handles double-encoding)
                try:
                    # Log raw message for debugging (first 100 chars)
                    logger.debug(f"🔍 [WS_RAW] {raw_data[:100]}...")
                    
                    # F2 FIX: Accept either flat or nested-by-mistake payloads; fail loudly with context
                    if isinstance(raw_data, str):
                        # First parse attempt
                        message = json.loads(raw_data)
                        
                        # F2 FIX: If somebody sent a JSON string as 'msg'
                        if isinstance(message, str):
                            logger.warning(f"⚠️ [WS_PARSE] Double-encoded JSON detected, parsing again...")
                            try:
                                message = json.loads(message)
                                logger.info(f"✅ [WS_PARSE] Double-encoding corrected successfully")
                            except Exception:
                                raise ValueError("audio_chunk: payload is a string and not valid JSON")
                        
                        # F2 FIX: If someone nested a stringified 'chunk' field, unwrap it
                        if isinstance(message, dict) and message.get("type") == "audio_chunk":
                            chunk = message
                            if isinstance(message.get("chunk"), str):
                                try:
                                    inner = json.loads(message["chunk"])
                                    # Merge if inner is dict and has pcm16, seq, samples
                                    if isinstance(inner, dict) and "pcm16" in inner:
                                        chunk = {**message, **inner}
                                        logger.info(f"✅ [WS_PARSE] Unwrapped nested chunk field")
                                        message = chunk
                                except Exception:
                                    pass  # fall through; validation will catch this
                                    
                    else:
                        raise ValueError("WebSocket message must be text")
                    
                    # Validate message is a dict
                    if not isinstance(message, dict):
                        raise ValueError(f"Parsed message is not a dict, got {type(message)}")
                        
                except json.JSONDecodeError as e:
                    logger.error(f"❌ [WS_PARSE] JSON decode error: {e}")
                    await send_error(websocket, "json_parse_error", f"Invalid JSON in WebSocket message")
                    continue
                except Exception as parse_error:
                    logger.error(f"❌ [WS_PARSE] JSON parse error: {parse_error}")
                    await send_error(websocket, "json_parse_error", f"Failed to parse message: {str(parse_error)}")
                    continue
                
                # Step 3: Extract message type safely
                try:
                    msg_type = message.get("type")
                    if not msg_type:
                        raise ValueError("Missing 'type' field in message")
                except Exception:
                    logger.error(f"❌ [WS_PARSE] Invalid message structure: {message}")
                    await send_error(websocket, "invalid_message", "Message must be JSON object with 'type' field")
                    continue
                
                # Log parsed message for debugging
                logger.debug(f"✅ [WS_PARSED] type={msg_type} keys={list(message.keys())} seq={message.get('seq', 'N/A')}")
                
                # Step 4: Dispatch to handlers
                if msg_type == "audio_chunk":
                    await handle_audio_chunk(message, session, websocket)
                
                elif msg_type == "chunk":  # Alternative format support
                    await handle_audio_chunk_alternative(message, session, websocket)
                    
                elif msg_type == "eos":
                    await handle_eos(session, websocket)
                    
                elif msg_type == "client_diag":  # Client diagnostic messages
                    await handle_client_diagnostic(message, session, websocket)
                    
                elif msg_type == "stop":  # Explicit stop signal
                    logger.info(f"🛑 STOP signal received for {session.connection_id}")
                    await handle_stop(session, websocket)
                    break  # Exit message loop immediately
                    
                else:
                    logger.warning(f"❓ Unknown message type: {msg_type}")
                    # Log full message for debugging format issues
                    logger.debug(f"🔍 [UNKNOWN_MSG] {json.dumps(message, default=str)[:200]}...")
                    
        except WebSocketDisconnect:
            logger.info(f"📡 Client disconnected: {connection_id}")
        except json.JSONDecodeError as e:
            logger.error(f"❌ JSON decode error: {e}")
            await send_error(websocket, "json_error", str(e))
        except Exception as e:
            logger.error(f"❌ Message loop error: {e}")
            await send_error(websocket, "message_error", str(e))
        
    except Exception as e:
        logger.error(f"❌ WebSocket connection error: {e}")
    finally:
        # Unregister connection from broadcasting
        _active_connections.discard(websocket)
        
        # Cleanup
        if 'session' in locals():
            # Stop processor task
            if session.processor_task and not session.processor_task.done():
                await session.audio_queue.put(None)  # Shutdown signal
                session.processor_task.cancel()
                try:
                    await session.processor_task
                except asyncio.CancelledError:
                    pass
                    
        # Stop heartbeat
        if 'heartbeat_task' in locals():
            heartbeat_task.cancel()
            try:
                await heartbeat_task
            except asyncio.CancelledError:
                pass
                
        logger.info(f"🔚 Session cleanup complete: {connection_id if 'connection_id' in locals() else 'unknown'}")

async def handle_audio_chunk_alternative(message: dict, session: SessionState, websocket: WebSocket):
    """Handle alternative audio chunk format: {"type":"chunk", "seq":..., "audio":{"format":"pcm16","data":<base64>}}"""
    try:
        # Check for alternative format structure
        if "audio" in message and isinstance(message["audio"], dict):
            audio_obj = message["audio"]
            if audio_obj.get("format") == "pcm16" and "data" in audio_obj:
                # Convert to standard format
                standard_message = {
                    "type": "audio_chunk",
                    "seq": message.get("seq"),
                    "pcm16": audio_obj["data"],
                    "sampleRate": message.get("sampleRate", 16000),
                    "timeMs": message.get("timeMs", 0)
                }
                logger.debug(f"🔄 Converted alternative format to standard for seq={message.get('seq')}")
                await handle_audio_chunk(standard_message, session, websocket)
                return
        
        # If conversion failed, log the format issue
        logger.error(f"❌ Unsupported alternative audio format: {json.dumps(message, default=str)[:100]}...")
        await send_error(websocket, "unsupported_format", "Alternative audio format not recognized")
        
    except Exception as e:
        logger.error(f"❌ Alternative audio chunk handler error: {e}")
        await send_error(websocket, "alternative_format_error", str(e))

async def handle_client_diagnostic(message: dict, session: SessionState, websocket: WebSocket):
    """Handle client diagnostic messages for debugging and monitoring."""
    try:
        level = message.get('level', 'info')
        note = message.get('note', 'unknown')
        seq = message.get('seq', -1)
        timestamp = message.get('timestamp', int(time.time() * 1000))
        
        # Log diagnostic with appropriate level
        if level == 'error':
            logger.error(f"🔍 [CLIENT_DIAG] {note} (seq={seq})")
        elif level == 'warn':
            logger.warning(f"🔍 [CLIENT_DIAG] {note} (seq={seq})")
        else:
            logger.info(f"🔍 [CLIENT_DIAG] {note} (seq={seq})")
        
        # Track diagnostic counts in session for heartbeat
        if not hasattr(session, 'client_diagnostics'):
            session.client_diagnostics = {}
        
        if note not in session.client_diagnostics:
            session.client_diagnostics[note] = 0
        session.client_diagnostics[note] += 1
        
        # Send acknowledgment back to client
        ack_msg = {
            'type': 'diag_ack',
            'level': level,
            'note': note,
            'seq': seq,
            'timestamp': int(time.time() * 1000)
        }
        await websocket.send_text(json.dumps(ack_msg))
        
    except Exception as e:
        logger.error(f"❌ [CLIENT_DIAG] Error handling diagnostic: {e}")

async def handle_audio_chunk(message: dict, session: SessionState, websocket: WebSocket):
    """Handle incoming audio chunk with comprehensive validation."""
    try:
        # CRITICAL FIX: Handle case where message might be passed as string
        if isinstance(message, str):
            logger.warning(f"⚠️ [AUDIO_CHUNK] Message passed as string, attempting to parse: {message[:100]}...")
            try:
                message = json.loads(message)
                logger.info(f"✅ [AUDIO_CHUNK] Successfully parsed string to dict")
            except Exception as e:
                error_msg = f"Failed to parse string message: {e}"
                logger.error(f"❌ [AUDIO_CHUNK] String parse error: {error_msg}")
                await send_error(websocket, "audio_chunk_error", error_msg)
                return
        
        # Step 1: Validate message is actually a dict (defensive)
        if not isinstance(message, dict):
            error_msg = f"Expected dict, got {type(message).__name__}: {str(message)[:100]}..."
            logger.error(f"❌ [AUDIO_CHUNK] Type error: {error_msg}")
            await send_error(websocket, "audio_chunk_error", error_msg)
            return
        
        # Step 2: Log received message structure for debugging
        logger.debug(f"🔍 [AUDIO_CHUNK_SCHEMA] Received keys: {list(message.keys())}")
        
        # Step 3: Validate and extract required fields with defensive access
        try:
            # Use .get() instead of direct access to avoid KeyError/TypeError
            seq = message.get("seq")
            pcm16_b64 = message.get("pcm16")
            sample_rate = message.get("sampleRate")
            time_ms = message.get("timeMs")
            
            # Additional fields that client might send (optional)
            samples = message.get("samples")  # Added in F4
            format_field = message.get("format")  # Added in F4
            
            # Validate required fields exist and are correct types
            if seq is None or not isinstance(seq, int):
                raise ValueError(f"seq must be integer, got {type(seq)}: {seq}")
            if pcm16_b64 is None or not isinstance(pcm16_b64, str):
                raise ValueError(f"pcm16 must be base64 string, got {type(pcm16_b64)}")
            if sample_rate is None or not isinstance(sample_rate, (int, float)):
                raise ValueError(f"sampleRate must be number, got {type(sample_rate)}: {sample_rate}")
            if time_ms is None or not isinstance(time_ms, (int, float)):
                raise ValueError(f"timeMs must be number, got {type(time_ms)}: {time_ms}")
                
        except Exception as field_error:
            error_msg = f"Field extraction/validation error: {field_error}"
            logger.error(f"❌ [AUDIO_CHUNK] {error_msg}")
            await send_error(websocket, "audio_chunk_error", error_msg)
            return
        
        # Step 4: AUDIO VALIDATION AND PROCESSING
        try:
            if not pcm16_b64:
                error_msg = 'pcm16 field is empty'
                logger.error(f"❌ [AUDIO_CHUNK] {error_msg}")
                await send_error(websocket, 'audio_chunk_error', error_msg)
                return
            
            # Decode base64 with strict validation
            try:
                audio_bytes = base64.b64decode(pcm16_b64, validate=True)
            except Exception as e:
                error_msg = f'bad base64: {e!s}'
                logger.error(f"❌ [AUDIO_CHUNK] {error_msg}")
                await send_error(websocket, 'audio_chunk_error', error_msg)
                return
            
            # F2 FIX: Validate byte length is even (PCM16 requirement) with clear message
            if len(audio_bytes) % 2 != 0:
                error_msg = "audio_chunk.pcm16 length must be even (PCM16 parity)"
                logger.error(f"❌ [AUDIO_CHUNK] {error_msg}: {len(audio_bytes)}")
                await send_error(websocket, 'audio_chunk_error', error_msg)
                return
            
            # Convert to numpy array for analysis
            pcm_samples = np.frombuffer(audio_bytes, dtype='<i2')  # little-endian int16
            
            if pcm_samples.size == 0:
                error_msg = 'empty_audio'
                logger.error(f"❌ [AUDIO_CHUNK] {error_msg}")
                await send_error(websocket, 'audio_chunk_error', error_msg)
                return
            
            # Compute audio quality metrics
            rms = float(np.sqrt(np.mean((pcm_samples.astype(np.float32)/32768.0)**2)))
            nonzero_ratio = (np.count_nonzero(pcm_samples) / pcm_samples.size)
            max_amp = int(np.max(np.abs(pcm_samples))) if pcm_samples.size > 0 else 0
            
            # SILENCE DETECTION - reject mostly silent chunks
            if rms < 1e-5 or nonzero_ratio < 0.01:
                # Don't process silent audio - send diagnostic instead
                status_msg = {
                    'type': 'status',
                    'code': 'audio_ignored',
                    'reason': 'silence',
                    'seq': seq,
                    'rms': rms,
                    'nonzero_ratio': nonzero_ratio,
                    'timestamp': int(time.time() * 1000)
                }
                await websocket.send_text(json.dumps(status_msg))
                logger.info(f"🔇 [AUDIO_SILENCE] seq={seq} ignored - RMS={rms:.6f} nonzero={nonzero_ratio:.3f}")
                return
            
            # Validate audio quality is reasonable
            if max_amp > 32767:
                error_msg = f'amplitude_overflow: {max_amp}'
                logger.error(f"❌ [AUDIO_CHUNK] {error_msg}")
                await send_error(websocket, 'audio_chunk_error', error_msg)
                return
            
            # Log audio diagnostics (can be reduced in production)
            first_8 = pcm_samples[:8].tolist() if len(pcm_samples) >= 8 else pcm_samples.tolist()
            logger.info(f"✅ [AUDIO_VALID] seq={seq} samples={len(pcm_samples)} rms={rms:.6f} "
                       f"nonzero={nonzero_ratio:.3f} max_amp={max_amp} first8={first_8}")
            
            # Use validated decode function for final processing
            pcm_float32 = decode_pcm16_le(audio_bytes)
                
        except Exception as validation_error:
            error_msg = f"Audio validation failed: {validation_error}"
            logger.error(f"❌ [AUDIO_CHUNK] {error_msg}")
            await send_error(websocket, 'audio_chunk_error', error_msg)
            return
            
        # 🔍 AUDIO DIAGNOSTICS - Log audio quality for debugging
        log_audio_diagnostics(audio_bytes, sample_rate, seq)
        
        # 🔧 SAMPLE RATE ENFORCEMENT - Strict validation
        if sample_rate != EXPECTED_SAMPLE_RATE:
            logger.error(f"❌ Sample rate mismatch for seq={seq}: got {sample_rate}Hz, expected {EXPECTED_SAMPLE_RATE}Hz")
            await send_error(websocket, "invalid_sample_rate", 
                           f"Sample rate {sample_rate}Hz not supported. Required: {EXPECTED_SAMPLE_RATE}Hz")
            return
            
        # Update session stats
        session.chunks_in += 1
        session.bytes_in += len(audio_bytes)
        
        # Check model readiness for informational purposes only - don't block processing
        asr_ready = _models_ready.get("asr", False)
        ser_ready = _models_ready.get("ser", False)
        vad_ready = _models_ready.get("vad", False)
        
        if not asr_ready:  
            # Models not ready - log status but continue processing to allow queue buildup
            logger.info(f"🔄 [QUEUE_ANYWAY] Models loading (ASR: {asr_ready}, SER: {ser_ready}, VAD: {vad_ready}) - queuing seq={seq} for later processing")
            
            # Send non-blocking status event to inform client
            status_msg = {
                "type": "status",
                "message": "models loading, queuing audio",
                "details": {
                    "asr": asr_ready,
                    "ser": ser_ready,
                    "vad": vad_ready,
                    "queued": True
                },
                "ts": int(time.time() * 1000)
            }
            await websocket.send_text(json.dumps(status_msg))
            # Continue to queue the chunk instead of returning
        
        # Models are ready - create audio chunk and queue for processing
        chunk = AudioChunk(
            seq=seq,
            audio_data=audio_bytes,
            sample_rate=sample_rate,
            timestamp_ms=time_ms
        )
        
        # Add to processing queue with aggressive backpressure (no dropping)
        try:
            session.audio_queue.put_nowait(chunk)
            logger.info(f"🎵 [PRODUCER] seq={seq} queued | queue_id={id(session.audio_queue)} size={session.audio_queue.qsize()}")
        except asyncio.QueueFull:
            # CRITICAL: Queue is full - this means we're processing too slowly!
            # Don't drop chunks - send backpressure signal to client
            logger.error(f"🚨 [BACKPRESSURE] Queue full ({session.audio_queue.qsize()}/50) - server cannot keep up!")
            logger.error(f"🚨 [BACKPRESSURE] Rejecting chunk seq={seq} - client should slow down or pause")
            
            await websocket.send(json.dumps({
                "type": "backpressure",
                "reason": "processing_overload", 
                "queueSize": session.audio_queue.qsize(),
                "message": "Server processing overloaded - reduce audio rate or pause"
            }))
            return  # Reject this chunk entirely
            
    except Exception as e:
        logger.error(f"❌ Audio chunk handling error: {e}")
        await send_error(websocket, "audio_chunk_error", str(e))

async def handle_eos(session: SessionState, websocket: WebSocket):
    """Handle end of speech with immediate queue flush and state reset."""
    try:
        logger.info(f"🎯 EOS received for {session.connection_id} - STOPPING ALL PROCESSING")
        
        # 🔄 FLUSH AND PROCESS PENDING WORK - Don't drop work on EOS
        queue_size_before = session.audio_queue.qsize()
        logger.info(f"🔄 EOS: Processing {queue_size_before} remaining chunks in queue")
        
        # Process all remaining chunks in queue instead of dropping them
        processed_chunks = 0
        try:
            while not session.audio_queue.empty():
                try:
                    chunk = session.audio_queue.get_nowait()
                    if chunk is not None:  # Skip shutdown signal
                        # Add to batch for processing
                        session.audio_batch.append(chunk)
                        processed_chunks += 1
                        
                        # Process in small batches to avoid overwhelming
                        if len(session.audio_batch) >= 5:  # Process every 5 chunks
                            await process_audio_batch(session, websocket)
                    session.audio_queue.task_done()
                except asyncio.QueueEmpty:
                    break
        except Exception as process_error:
            logger.warning(f"⚠️ Queue processing error: {process_error}")
        
        logger.info(f"🔄 EOS: Processed {processed_chunks}/{queue_size_before} remaining chunks")
        
        # 🔄 PROCESS FINAL BATCH - Don't lose partial batches
        final_asr_events = 0
        final_ser_events = 0
        if session.audio_batch:
            logger.info(f"🔄 [EOS_FINAL] Processing final batch of {len(session.audio_batch)} chunks")
            try:
                # Force process any remaining batch
                logger.info(f"🔄 [EOS_FINAL] Calling process_audio_batch for final processing...")
                await process_audio_batch(session, websocket)
                final_asr_events = session.asr_events_out
                
                # Only process SER if enabled
                if session.features.get("ser", False):
                    logger.info(f"🔄 [EOS_FINAL] Calling process_ser_batch for final processing...")
                    await process_ser_batch(session, websocket) 
                final_ser_events = session.ser_events_out
                logger.info(f"✅ [EOS_FINAL] Final batch processed - ASR events: {final_asr_events}, SER events: {final_ser_events}")
            except Exception as final_batch_error:
                logger.exception(f"❌ [EOS_FINAL] Final batch processing CRASHED: {final_batch_error}")
                
        # 🔄 MANUAL FLUSH - Force process any remaining ASR buffer content
        if session.asr_buffer and session.features.get("asr", False):
            logger.info(f"🔄 [EOS_MANUAL_FLUSH] Manual ASR flush with {len(session.asr_buffer)} buffered segments")
            try:
                logger.info(f"🔄 [EOS_MANUAL_FLUSH] Calling process_asr_final...")
                final_text = await process_asr_final(session)
                if final_text:
                    logger.info(f"✅ [EOS_MANUAL_FLUSH] Got final ASR text: '{final_text}'")
                    # Send final ASR result
                    asr_final_msg = {
                        "type": "asr_result",
                        "text": final_text,
                        "partial": False,
                        "final": True,
                        "ts": int(time.time() * 1000)
                    }
                    await websocket.send_text(json.dumps(asr_final_msg))
                    session.asr_events_out += 1
                    logger.info(f"📤 [EOS_MANUAL_FLUSH] Sent final ASR result: '{final_text}'")
                else:
                    logger.warning(f"⚠️ [EOS_MANUAL_FLUSH] No final ASR text generated")
            except Exception as flush_error:
                logger.exception(f"❌ [EOS_MANUAL_FLUSH] Manual ASR flush CRASHED: {flush_error}")
                
        # 🔄 MANUAL SER FLUSH - Force process any remaining SER buffer content  
        if session.ser_audio_buffer and session.features.get("ser", False):
            logger.info(f"🔄 [EOS_SER_FLUSH] Manual SER flush with {len(session.ser_audio_buffer)} buffered segments")
            try:
                combined_ser_audio = safe_concatenate(session.ser_audio_buffer)
                if len(combined_ser_audio) > 0:
                    logger.info(f"🔄 [EOS_SER_FLUSH] Calling process_ser for final processing...")
                    emotion, confidence = await process_ser(combined_ser_audio, websocket, 999999)
                    if emotion and confidence > 0.3:
                        # Send final SER result
                        ser_final_msg = {
                            "type": "ser_result",
                            "emotion": emotion,
                            "confidence": confidence,
                            "final": True,
                            "ts": int(time.time() * 1000)
                        }
                        await websocket.send_text(json.dumps(ser_final_msg))
                        session.ser_events_out += 1
                        logger.info(f"📤 [EOS_SER_FLUSH] Sent final SER result: {emotion} ({confidence:.3f})")
                    else:
                        logger.warning(f"⚠️ [EOS_SER_FLUSH] No valid SER result: {emotion} ({confidence:.3f})")
            except Exception as ser_flush_error:
                logger.exception(f"❌ [EOS_SER_FLUSH] Manual SER flush CRASHED: {ser_flush_error}")
        
        # 🧹 CLEAR ALL BUFFERS - Prevent stale transcriptions
        asr_count = len(session.asr_buffer)
        ser_count = len(session.ser_audio_buffer)
        batch_count = len(session.audio_batch)
        logger.info(f"[CANARY] buffer_clear reason=eos_complete asr_segments={asr_count} ser_segments={ser_count} batch_chunks={batch_count}")
        session.audio_batch.clear()
        session.asr_buffer.clear()
        session.ser_audio_buffer.clear()
        
        logger.info(f"🧹 EOS: Cleared all audio buffers and ASR hypotheses")
        
        # 🛑 SIGNAL CONSUMER TO STOP - Send shutdown signal
        try:
            await session.audio_queue.put(None)  # Shutdown signal for consumer
            logger.info(f"🛑 EOS: Sent shutdown signal to consumer task")
        except Exception as shutdown_error:
            logger.warning(f"⚠️ Consumer shutdown signal failed: {shutdown_error}")
        
        # 📊 FINAL STATS REPORT
        final_stats = {
            "totalChunks": session.chunks_in,
            "asrEvents": session.asr_events_out,
            "serEvents": session.ser_events_out,
            "finalQueueSize": session.audio_queue.qsize()
        }
        
        # Send EOS confirmation with final stats
        eos_msg = {
            "type": "eos",
            "reason": "processed",
            "stats": final_stats,
            "ts": int(time.time() * 1000)
        }
        
        try:
            await websocket.send_text(json.dumps(eos_msg))
            logger.info(f"📤 EOS confirmation sent: {final_stats}")
        except Exception as send_error:
            logger.error(f"❌ Failed to send EOS confirmation: {send_error}")
        
    except Exception as e:
        logger.error(f"❌ EOS handling error: {e}")
        # Still try to send a basic EOS confirmation
        try:
            error_eos_msg = {
                "type": "eos",
                "reason": "error",
                "error": str(e),
                "ts": int(time.time() * 1000)
            }
            await websocket.send_text(json.dumps(error_eos_msg))
        except:
            pass  # If this fails too, give up gracefully

async def handle_stop(session: SessionState, websocket: WebSocket):
    """Handle explicit stop signal with immediate session termination."""
    try:
        logger.info(f"🛑 STOP received for {session.connection_id} - IMMEDIATE SHUTDOWN")
        
        # 🚨 EMERGENCY QUEUE FLUSH - Drop everything immediately
        queue_size_before = session.audio_queue.qsize()
        
        # Cancel processor task immediately
        if session.processor_task and not session.processor_task.done():
            session.processor_task.cancel()
            logger.info(f"🛑 STOP: Cancelled processor task")
            
            try:
                await asyncio.wait_for(session.processor_task, timeout=1.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                logger.info(f"🛑 STOP: Processor task terminated")
            except Exception as e:
                logger.warning(f"⚠️ STOP: Processor task cleanup error: {e}")
        
        # Emergency queue drain
        drained_chunks = 0
        try:
            while not session.audio_queue.empty():
                try:
                    _ = session.audio_queue.get_nowait()
                    session.audio_queue.task_done()
                    drained_chunks += 1
                except asyncio.QueueEmpty:
                    break
        except Exception as drain_error:
            logger.warning(f"⚠️ STOP: Emergency queue drain error: {drain_error}")
        
        # Clear all buffers immediately
        asr_count = len(session.asr_buffer)
        ser_count = len(session.ser_audio_buffer)
        batch_count = len(session.audio_batch)
        logger.info(f"[CANARY] buffer_clear reason=stop_emergency asr_segments={asr_count} ser_segments={ser_count} batch_chunks={batch_count}")
        session.audio_batch.clear()
        session.asr_buffer.clear()
        session.ser_audio_buffer.clear()
        
        logger.info(f"🗑️ STOP: Emergency cleanup - drained {drained_chunks}/{queue_size_before} chunks, cleared all buffers")
        
        # Send stop confirmation
        stop_msg = {
            "type": "stop_confirmed",
            "message": "Session terminated immediately",
            "stats": {
                "drainedChunks": drained_chunks,
                "totalProcessed": session.chunks_in,
                "finalASREvents": session.asr_events_out,
                "finalSEREvents": session.ser_events_out
            },
            "ts": int(time.time() * 1000)
        }
        
        try:
            await websocket.send_text(json.dumps(stop_msg))
            logger.info(f"📤 STOP confirmation sent: emergency cleanup completed")
        except Exception as send_error:
            logger.error(f"❌ Failed to send STOP confirmation: {send_error}")
        
    except Exception as e:
        logger.error(f"❌ STOP handling error: {e}")

async def process_asr_batch(audio_data: np.ndarray, session: SessionState, websocket: WebSocket):
    """Process ASR on a batch of audio data."""
    global _asr_success_count, _asr_error_count
    
    try:
        logger.info(f"[CANARY] asr_flush_before buffer_size={len(session.asr_buffer)} samples={len(audio_data)}")
        logger.info(f"🎙️ [ASR_INVOKE] Starting ASR processing: {len(audio_data)} samples")
        
        if not _models_ready["asr"] or _asr_model is None:
            logger.warning(f"❌ [ASR_INVOKE] ASR model not ready - models_ready_asr={_models_ready['asr']}, asr_model_exists={_asr_model is not None}")
            _asr_error_count += 1
            await send_error(websocket, "asr_model_not_ready", "ASR model not loaded yet")
            return
            
        if len(audio_data) < 800:  # Lowered from 1600 to 800 (50ms instead of 100ms)
            logger.warning(f"❌ [ASR_INVOKE] Insufficient audio: {len(audio_data)} samples (need ≥800)")
            _asr_error_count += 1
            return
            
        # Enhanced audio diagnostics for ASR input
        rms_db = rms_dbfs((audio_data * 32768.0).astype(np.int16))
        logger.info(f"🎙️ [ASR_INVOKE] Processing {len(audio_data)} samples, RMS={rms_db:.1f}dBFS")
        
        def transcribe_batch():
            try:
                logger.info("🎙️ [ASR_EXEC] Starting Whisper transcription...")
                start_time = time.time()
                
                result = _asr_model["model"].transcribe(
                    audio_data,
                    language="en", 
                    task="transcribe",
                    temperature=0.0,
                    beam_size=5,
                    verbose=False
                )
                
                exec_time = time.time() - start_time
                text = result.get("text", "").strip()
                
                # Extract confidence from segments
                segments = result.get("segments", [])
                avg_confidence = 0.0
                
                if segments:
                    confidences = [seg.get("avg_logprob", 0.0) for seg in segments]
                    # Convert log probability to confidence (roughly)
                    avg_confidence = np.exp(np.mean(confidences)) if confidences else 0.0
                
                logger.info(f"🎙️ [ASR_EXEC] Whisper completed in {exec_time:.2f}s, result_len={len(text)}, conf={avg_confidence:.3f}")
                logger.info(f"[CANARY] asr_flush_after result_text='{text}' confidence={avg_confidence:.3f}")
                return {"text": text, "confidence": avg_confidence}
                
            except Exception as e:
                # SAVE FAILING AUDIO FOR DEBUGGING (per user requirements)
                try:
                    session_id = session.connection_id if session else "unknown"
                    fname = os.path.join(tempfile.gettempdir(), f"fail_asr_{session_id}_{uuid.uuid4().hex[:8]}.wav")
                    
                    # Save audio to WAV file for debugging
                    try:
                        import soundfile as sf
                        sf.write(fname, audio_data, samplerate=16000)
                        logger.error(f"💾 [ASR_DEBUG] Saved failing audio to {fname}")
                        
                        # Include buffer summary in error
                        rms = np.sqrt(np.mean(audio_data**2))
                        length = len(audio_data)
                        min_val = np.min(audio_data)
                        max_val = np.max(audio_data)
                        nonzero_ratio = np.count_nonzero(audio_data) / len(audio_data)
                        
                        logger.error(f"🔍 [ASR_DEBUG] Buffer summary - len={length}, rms={rms:.6f}, min={min_val:.6f}, max={max_val:.6f}, nonzero={nonzero_ratio:.3f}")
                        
                    except ImportError:
                        logger.warning("⚠️ soundfile not available for audio debugging")
                        # Fallback: save raw numpy data
                        np.save(fname.replace('.wav', '.npy'), audio_data)
                        logger.error(f"💾 [ASR_DEBUG] Saved failing audio as numpy array to {fname.replace('.wav', '.npy')}")
                        
                except Exception as save_error:
                    logger.error(f"❌ Failed to save failing audio: {save_error}")
                
                logger.exception(f"❌ [ASR_EXEC] Transcription error: {e}")
                return None
                
        result = await asyncio.get_event_loop().run_in_executor(_executor, transcribe_batch)
        
        if result:
            text = result.get("text", "")
            confidence = result.get("confidence", 0.0)
            
            if text:
                # Calculate audio duration for quality gating
                duration_ms = (len(audio_data) / 16000) * 1000
                
                # 🔧 ASR QUALITY GATING - Apply validation for batch results
                is_valid, reason = validate_asr_quality(audio_data, text, duration_ms)
                
                if not is_valid:
                    logger.info(f"🔧 [ASR_GATING] Batch result rejected: {reason} | text='{text}' dur={duration_ms:.0f}ms conf={confidence:.3f}")
                    _asr_error_count += 1
                    return
                    
                # Additional confidence check
                if confidence < MIN_CONFIDENCE:
                    logger.info(f"🔧 [ASR_GATING] Batch result rejected: low confidence {confidence:.3f} < {MIN_CONFIDENCE} | text='{text}'")
                    _asr_error_count += 1
                    return
                    
                logger.info(f"✅ [ASR_SUCCESS] Got transcript: \"{text[:100]}...\" ({len(text)} chars) dur={duration_ms:.0f}ms conf={confidence:.3f}")
                
                # 🔍 ENHANCED SEND LOGGING - Log before sending ASR result
                asr_msg = {
                    "type": "asr_result",  # Changed to asr_result for clarity
                    "transcript": text,
                    "partial": False,
                    "confidence": confidence,
                    "duration_ms": duration_ms,
                    "ts": int(time.time() * 1000),
                    "connection_id": session.connection_id
                }
                
                try:
                    logger.info(f"📤 [ASR_SEND] Sending ASR result to {session.connection_id}")
                    await websocket.send_text(json.dumps(asr_msg))
                    
                    # 🔧 COUNTER SYNC - Only increment after successful send
                    session.asr_events_out += 1
                    _asr_success_count += 1
                    logger.info(f"✅ [ASR_SENT] ASR message delivered, session_events={session.asr_events_out}, global_success={_asr_success_count}")
                    
                except Exception as send_error:
                    _asr_error_count += 1
                    logger.error(f"❌ [ASR_SEND_FAILED] Failed to send ASR result: {send_error}")
                    raise
            else:
                logger.warning(f"❌ [ASR_EMPTY] No transcript returned from Whisper")
                _asr_error_count += 1
            
        else:
            logger.warning(f"❌ [ASR_EMPTY] No result returned from Whisper")
            _asr_error_count += 1
        
        # Add to ASR buffer for final processing with type validation
        if isinstance(audio_data, np.ndarray) and audio_data.size > 0:
            session.asr_buffer.append(audio_data)
            logger.debug(f"✅ [ASR_BUFFER] Added {len(audio_data)} samples to ASR buffer (final)")
        else:
            logger.error(f"❌ [ASR_BUFFER] Invalid audio_data type for final processing: {type(audio_data)}, skipping")
        
    except Exception as e:
        logger.error(f"❌ ASR batch processing error: {e}")

async def force_process_audio_batch(session: SessionState, websocket: WebSocket):
    """Force process any remaining audio in the batch for EOS."""
    try:
        if not session.audio_batch:
            return
            
        logger.info(f"🔧 Force processing {len(session.audio_batch)} remaining audio chunks")
        
        # Process ASR on remaining batch with enforced PCM16 LE decoding
        batch_audio = []
        for chunk in session.audio_batch:
            try:
                audio_float32 = decode_pcm16_le(chunk.audio_data)
                batch_audio.append(audio_float32)
            except Exception as e:
                logger.error(f"❌ Audio decoding error in force processing: {e}")
                continue
        
        if batch_audio:
            combined_audio = safe_concatenate(batch_audio)
            
            # Process with ASR
            if _asr_model and len(combined_audio) > 0:
                logger.info(f"🎙️ Force ASR processing {len(combined_audio)} samples")
                await process_asr_batch(combined_audio, session, websocket)
            
            # Add to SER buffer for final processing
            session.ser_audio_buffer.append(combined_audio)
        
        # Clear the batch
        session.audio_batch.clear()
        logger.info("✅ Force processing completed")
        
    except Exception as e:
        logger.error(f"❌ Force processing error: {e}")

async def process_ser_final(session: SessionState, websocket: WebSocket):
    """Process final SER emotion on buffered audio."""
    try:
        if not session.ser_audio_buffer or not _ser_model:
            return
            
        # Combine all SER audio segments with safe concatenation
        combined_audio = safe_concatenate(session.ser_audio_buffer)
        
        if len(combined_audio) < 1600:  # Need at least 0.1s of audio at 16kHz
            logger.warning(f"⚠️ Insufficient audio for final SER: {len(combined_audio)} samples")
            return
            
        logger.info(f"🎭 Processing final SER on {len(combined_audio)} samples")
        
        # Process with SER model
        def run_ser():
            try:
                # Ensure audio is in correct format for SER
                if len(combined_audio.shape) > 1:
                    audio_mono = combined_audio.mean(axis=1)
                else:
                    audio_mono = combined_audio
                    
                # Run SER inference
                result = _ser_model(audio_mono, sampling_rate=16000)
                emotion_scores = result.logits.softmax(dim=-1).detach().cpu().numpy()[0]
                
                emotions = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
                emotion_dict = {emotions[i]: float(emotion_scores[i]) for i in range(len(emotions))}
                top_emotion = emotions[np.argmax(emotion_scores)]
                confidence = float(np.max(emotion_scores))
                
                return {
                    "emotion": top_emotion,
                    "confidence": confidence,
                    "all_emotions": emotion_dict
                }
                
            except Exception as e:
                logger.error(f"❌ SER inference error: {e}")
                return None
        
        # Run SER in executor
        ser_result = await asyncio.get_event_loop().run_in_executor(_executor, run_ser)
        
        if ser_result:
            # Send final SER result
            ser_msg = {
                "type": "ser",
                "emotion": ser_result["emotion"],
                "confidence": ser_result["confidence"],
                "emotions": ser_result["all_emotions"],
                "final": True,
                "ts": int(time.time() * 1000)
            }
            
            await websocket.send_text(json.dumps(ser_msg))
            session.ser_events_out += 1
            
            logger.info(f"📤 SER(final)#{session.ser_events_out}: {ser_result['emotion']} ({ser_result['confidence']:.3f})")
        
        # Clear SER buffer
        session.ser_audio_buffer.clear()
        
    except Exception as e:
        logger.error(f"❌ Final SER processing error: {e}")

async def send_heartbeat(websocket: WebSocket, session: SessionState):
    """Send periodic heartbeat with stats."""
    try:
        while True:
            await asyncio.sleep(12)  # 12 second interval
            
            # Enhanced diagnostic telemetry (per user requirements)
            heartbeat_msg = {
                "type": "heartbeat",
                "server_time": int(time.time() * 1000),
                "ts": time.time(),
                "stats": {
                    # Basic counters
                    "chunksIn": session.chunks_in,
                    "bytesIn": session.bytes_in,
                    "asrEventsOut": session.asr_events_out,
                    "serEventsOut": session.ser_events_out,
                    "queueSize": session.audio_queue.qsize(),
                    "modelsReady": _models_ready,
                    
                    # Enhanced session-specific counters
                    "asr_success": getattr(session, 'asr_success', 0),
                    "asr_errors": getattr(session, 'asr_errors', 0),
                    "ser_success": getattr(session, 'ser_success', 0),
                    "ser_errors": getattr(session, 'ser_errors', 0),
                    
                    # Audio quality metrics
                    "totalSamples": getattr(session, 'total_samples', 0),
                    "silenceDropped": getattr(session, 'silence_chunks_dropped', 0),
                    "invalidDropped": getattr(session, 'invalid_chunks_dropped', 0),
                    
                    # Buffer state information
                    "asrBufferSamples": session.get_asr_buffer_total_samples() if hasattr(session, 'get_asr_buffer_total_samples') else 0,
                    "serBufferSamples": session.get_ser_buffer_total_samples() if hasattr(session, 'get_ser_buffer_total_samples') else 0,
                    
                    # Client diagnostic counts
                    "clientDiagnostics": getattr(session, 'client_diagnostics', {}),
                    
                    # Global error tracking (shared across all sessions)
                    "globalAsrErrors": _asr_error_count,
                    "globalSerErrors": _ser_error_count,
                    "globalAsrSuccess": _asr_success_count,
                    "globalSerSuccess": _ser_success_count
                }
            }
            
            await websocket.send_text(json.dumps(heartbeat_msg))
            logger.debug(f"💓 Heartbeat sent: {heartbeat_msg['stats']}")
            
    except asyncio.CancelledError:
        logger.debug("💓 Heartbeat cancelled")
    except Exception as e:
        logger.error(f"💓 Heartbeat error: {e}")