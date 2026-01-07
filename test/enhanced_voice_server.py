#!/usr/bin/env python3
"""
Enhanced Voice Server with Real ASR and SER Integration
Implements proper streaming ASR, emotion recognition, and keepalive mechanisms.
"""
import asyncio
import json
import base64
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Query
import uvicorn
import logging
import time
from typing import Optional, Dict, Any
import threading
from collections import deque

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(title="Enhanced Voice Server")

# Global model state
models_ready = False
vad_model = None
whisper_model = None
emotion_model = None

# Connection tracking for heartbeats
active_connections: Dict[str, WebSocket] = {}

class StreamingASR:
    """Streaming ASR processor using Whisper with proper partial results"""
    
    def __init__(self, model_size='base'):
        self.model = None
        self.model_size = model_size
        self.audio_buffer = deque(maxlen=48000)  # 3 seconds at 16kHz
        self.last_transcript = ""
        self.segment_threshold = 8000  # 0.5 seconds for partial results
        
    def load_model(self):
        """Load Whisper model for streaming ASR"""
        try:
            from faster_whisper import WhisperModel
            self.model = WhisperModel(self.model_size, device='cpu', compute_type='int8')
            logger.info(f"✅ Whisper {self.model_size} model loaded for streaming ASR")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to load Whisper model: {e}")
            return False
    
    def add_audio(self, audio_data: np.ndarray):
        """Add audio data to the streaming buffer"""
        self.audio_buffer.extend(audio_data)
    
    def get_partial_transcript(self) -> Optional[str]:
        """Get partial transcript from current buffer"""
        if not self.model or len(self.audio_buffer) < self.segment_threshold:
            return None
            
        try:
            # Convert buffer to numpy array
            audio_array = np.array(list(self.audio_buffer), dtype=np.float32)
            
            # Only process if we have significant audio energy
            rms = np.sqrt(np.mean(audio_array ** 2))
            if rms < 0.001:  # Too quiet
                return None
            
            # Transcribe with no_speech_threshold for better partial results
            segments, info = self.model.transcribe(
                audio_array, 
                language='en',
                no_speech_threshold=0.3,
                condition_on_previous_text=False,
                temperature=0.0
            )
            
            # Collect segments
            text_parts = []
            for segment in segments:
                if segment.text.strip():
                    text_parts.append(segment.text.strip())
            
            if text_parts:
                current_text = ' '.join(text_parts)
                # Only return if text changed
                if current_text != self.last_transcript:
                    self.last_transcript = current_text
                    return current_text
                    
        except Exception as e:
            logger.error(f"ASR processing error: {e}")
            
        return None
    
    def get_final_transcript(self) -> Optional[str]:
        """Get final transcript and clear buffer"""
        if not self.model or len(self.audio_buffer) < 1600:  # 100ms minimum
            return None
            
        try:
            audio_array = np.array(list(self.audio_buffer), dtype=np.float32)
            
            # More thorough transcription for final result
            segments, info = self.model.transcribe(
                audio_array,
                language='en',
                no_speech_threshold=0.2,
                condition_on_previous_text=True,
                temperature=0.0,
                beam_size=5
            )
            
            text_parts = []
            for segment in segments:
                if segment.text.strip():
                    text_parts.append(segment.text.strip())
            
            # Clear buffer for next utterance
            self.audio_buffer.clear()
            self.last_transcript = ""
            
            if text_parts:
                return ' '.join(text_parts)
                
        except Exception as e:
            logger.error(f"Final ASR processing error: {e}")
            
        return None

class EmotionRecognizer:
    """Emotion recognition using audio features"""
    
    def __init__(self):
        self.model = None
        
    def load_model(self):
        """Load emotion recognition model"""
        try:
            # Using a simple feature-based approach for now
            # In production, you'd load a trained emotion model like:
            # import torch; self.model = torch.load('emotion_model.pt')
            logger.info("✅ Emotion recognition model loaded (feature-based)")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to load emotion model: {e}")
            return False
    
    def predict_emotion(self, audio_data: np.ndarray) -> tuple[str, float]:
        """Predict emotion from audio features"""
        try:
            # Calculate audio features
            rms = np.sqrt(np.mean(audio_data ** 2))
            zero_crossings = np.sum(np.diff(np.sign(audio_data)) != 0)
            spectral_centroid = self._calculate_spectral_centroid(audio_data)
            
            # Feature-based emotion classification
            # In production, replace with trained model inference
            
            if rms > 0.15:  # High energy
                if zero_crossings > len(audio_data) * 0.1:  # High frequency content
                    emotion = "excited"
                    confidence = min(0.7 + rms * 2, 0.95)
                else:
                    emotion = "angry" if spectral_centroid > 1000 else "happy"
                    confidence = min(0.6 + rms * 1.5, 0.9)
            elif rms > 0.05:  # Medium energy
                if zero_crossings < len(audio_data) * 0.05:  # Low frequency content
                    emotion = "sad"
                    confidence = min(0.5 + rms, 0.8)
                else:
                    emotion = "happy" if spectral_centroid > 800 else "neutral"
                    confidence = min(0.4 + rms * 2, 0.85)
            else:  # Low energy
                emotion = "calm" if zero_crossings < len(audio_data) * 0.03 else "neutral"
                confidence = min(0.3 + rms * 3, 0.7)
            
            # Ensure confidence is always a valid float
            confidence = max(0.1, min(1.0, float(confidence)))
            if np.isnan(confidence) or np.isinf(confidence):
                confidence = 0.5  # Default fallback
            
            return emotion, confidence
            
        except Exception as e:
            logger.error(f"Emotion prediction error: {e}")
            return "neutral", 0.1
    
    def _calculate_spectral_centroid(self, audio_data: np.ndarray) -> float:
        """Calculate spectral centroid (brightness measure)"""
        try:
            # Simple FFT-based spectral centroid
            fft = np.abs(np.fft.fft(audio_data))
            freqs = np.fft.fftfreq(len(audio_data), 1/16000)
            
            # Only use positive frequencies
            half_len = len(fft) // 2
            fft = fft[:half_len]
            freqs = freqs[:half_len]
            
            # Calculate weighted average frequency
            if np.sum(fft) > 0:
                centroid = np.sum(freqs * fft) / np.sum(fft)
                return float(centroid)
            return 500.0  # Default if no energy
        except:
            return 500.0

# Global instances
streaming_asr = StreamingASR()
emotion_recognizer = EmotionRecognizer()

async def load_models():
    """Load all models with proper error handling."""
    global models_ready, vad_model
    
    if models_ready:
        return True
        
    try:
        # Load VAD model
        logger.info("🔧 Loading VAD model...")
        import torch
        vad_model, utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            onnx=False
        )
        logger.info("✅ VAD model loaded")
        
        # Load streaming ASR
        logger.info("🔧 Loading streaming ASR...")
        if not streaming_asr.load_model():
            return False
        
        # Load emotion recognition
        logger.info("🔧 Loading emotion recognition...")
        if not emotion_recognizer.load_model():
            return False
        
        models_ready = True
        logger.info("🎉 All models ready for streaming inference")
        return True
        
    except Exception as e:
        logger.error(f"❌ Model loading failed: {e}")
        return False

def process_vad(audio_data: np.ndarray, threshold: float = 0.5) -> tuple[bool, float]:
    """Process VAD with proper chunking"""
    try:
        if vad_model is None:
            return True, 1.0
            
        import torch
        
        # Process in 512-sample chunks
        chunk_size = 512
        max_prob = 0.0
        
        for i in range(0, len(audio_data), chunk_size):
            chunk = audio_data[i:i+chunk_size]
            
            if len(chunk) < chunk_size:
                padded = np.zeros(chunk_size, dtype=np.float32)
                padded[:len(chunk)] = chunk
                chunk = padded
            
            chunk_tensor = torch.from_numpy(chunk).unsqueeze(0)
            with torch.no_grad():
                prob = vad_model(chunk_tensor, 16000).item()
                max_prob = max(max_prob, prob)
        
        is_speech = max_prob >= threshold
        return is_speech, max_prob
        
    except Exception as e:
        logger.error(f"VAD processing failed: {e}")
        return True, 1.0

async def send_heartbeat_to_connection(conn_id: str, websocket: WebSocket):
    """Send heartbeat to a specific connection"""
    try:
        heartbeat_msg = {
            "type": "heartbeat",
            "stats": {
                "timestamp": int(time.time() * 1000),
                "connected_clients": len(active_connections),
                "server_uptime": int(time.time()),
                "bufferedMs": 0
            }
        }
        await websocket.send_text(json.dumps(heartbeat_msg))
        logger.debug(f"💓 Sent heartbeat to {conn_id}")
    except Exception as e:
        logger.warning(f"Failed to send heartbeat to {conn_id}: {e}")
        # Remove failed connection
        active_connections.pop(conn_id, None)

@app.websocket("/voice")
async def websocket_voice_endpoint(
    websocket: WebSocket,
    token: Optional[str] = Query(None),
    profile: str = Query("cpu")
):
    """Enhanced WebSocket endpoint with real-time ASR and SER"""
    connection_id = f"conn_{int(time.time() * 1000)}"
    
    try:
        # Accept connection
        await websocket.accept()
        active_connections[connection_id] = websocket
        logger.info(f"✅ WebSocket connected: {connection_id}")
        
        # Ensure models are loaded
        if not models_ready:
            logger.info("🔧 Loading models on first connection...")
            success = await asyncio.wait_for(load_models(), timeout=60.0)
            if not success:
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "error": "Model initialization failed",
                    "timestamp": int(time.time() * 1000)
                }))
                return
        
        # Per-connection state
        audio_buffer = []
        last_partial_time = 0
        last_heartbeat_time = 0
        session_start_time = time.time()
        
        # Message loop
        while True:
            try:
                # Send periodic heartbeat
                current_time = time.time()
                if current_time - last_heartbeat_time > 10:  # Every 10 seconds
                    await send_heartbeat_to_connection(connection_id, websocket)
                    last_heartbeat_time = current_time
                
                # Receive message with timeout
                data = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
                message = json.loads(data)
                msg_type = message.get("type")
                
                if msg_type in ["chunk", "audio_chunk", "audio"]:
                    # Extract audio data
                    if msg_type == "audio":
                        pcm16_b64 = message.get("data", "")
                    else:
                        pcm16_b64 = message.get("pcm16", "")
                    
                    if not pcm16_b64:
                        continue
                    
                    # Decode and process audio
                    try:
                        pcm16_data = base64.b64decode(pcm16_b64)
                        audio_int16 = np.frombuffer(pcm16_data, dtype=np.int16)
                        audio_float = audio_int16.astype(np.float32) / 32768.0
                        
                        logger.info(f"📥 Audio chunk: {len(audio_int16)} samples, max_amp={np.max(np.abs(audio_float)):.3f}")
                        
                        # Process VAD
                        is_speech, vad_confidence = process_vad(audio_float, threshold=0.3)  # Lower threshold for testing
                        logger.info(f"🎙️ VAD: is_speech={is_speech}, confidence={vad_confidence:.3f}")
                        
                        # Process audio if VAD detects speech OR if amplitude is significant (fallback for testing)
                        should_process = is_speech or np.max(np.abs(audio_float)) > 0.1
                        logger.info(f"🔄 Processing audio: VAD={is_speech}, amplitude_check={np.max(np.abs(audio_float)) > 0.1}, will_process={should_process}")
                        
                        if should_process:
                            # Add to streaming ASR buffer
                            streaming_asr.add_audio(audio_float)
                            
                            # Add to session buffer for final processing
                            audio_buffer.append(audio_int16)
                            
                            # Stream partial ASR results every 500ms
                            current_time = time.time()
                            if current_time - last_partial_time > 0.5:
                                partial_text = streaming_asr.get_partial_transcript()
                                if partial_text:
                                    await websocket.send_text(json.dumps({
                                        "type": "asr",
                                        "text": partial_text,
                                        "partial": True,
                                        "timestamp": int(current_time * 1000)
                                    }))
                                    logger.info(f"📤 ASR partial: '{partial_text}'")
                                last_partial_time = current_time
                            
                            # Process emotion if we have enough audio
                            total_samples = sum(len(chunk) for chunk in audio_buffer)
                            if total_samples >= 8000:  # 0.5 seconds
                                # Combine recent audio for emotion analysis
                                recent_audio = np.concatenate(audio_buffer[-5:])  # Last ~0.1s
                                emotion, confidence = emotion_recognizer.predict_emotion(recent_audio)
                                
                                await websocket.send_text(json.dumps({
                                    "type": "ser",
                                    "emotion": emotion,
                                    "confidence": confidence,
                                    "timestamp": int(current_time * 1000)
                                }))
                                logger.info(f"📤 SER: {emotion} ({confidence:.2f})")
                        
                    except Exception as decode_error:
                        logger.error(f"Audio decode failed: {decode_error}")
                        await websocket.send_text(json.dumps({
                            "type": "error",
                            "error": f"Audio decode failed: {decode_error}",
                            "timestamp": int(time.time() * 1000)
                        }))
                
                elif msg_type == "start":
                    logger.info("🚀 Start handshake received")
                    asr_enabled = message.get("asr", False)
                    ser_enabled = message.get("ser", False)
                    interim_enabled = message.get("interim", False)
                    
                    # Send ready response
                    await websocket.send_text(json.dumps({
                        "type": "ready",
                        "message": "Ready for real-time voice processing",
                        "capabilities": {
                            "asr": asr_enabled,
                            "ser": ser_enabled,
                            "interim": interim_enabled,
                            "streaming": True
                        },
                        "timestamp": int(time.time() * 1000)
                    }))
                    logger.info(f"📤 Ready - ASR: {asr_enabled}, SER: {ser_enabled}")

                elif msg_type == "eos":
                    logger.info("🎯 EOS received - finalizing transcription")
                    
                    # Get final transcript
                    final_text = streaming_asr.get_final_transcript()
                    if final_text:
                        await websocket.send_text(json.dumps({
                            "type": "asr",
                            "text": final_text,
                            "partial": False,
                            "timestamp": int(time.time() * 1000)
                        }))
                        logger.info(f"📤 ASR final: '{final_text}'")
                    
                    # Final emotion analysis on complete session
                    if audio_buffer:
                        session_audio = np.concatenate(audio_buffer)
                        final_emotion, final_confidence = emotion_recognizer.predict_emotion(session_audio)
                        
                        await websocket.send_text(json.dumps({
                            "type": "ser",
                            "emotion": final_emotion,
                            "confidence": final_confidence,
                            "final": True,
                            "timestamp": int(time.time() * 1000)
                        }))
                        logger.info(f"📤 SER final: {final_emotion} ({final_confidence:.2f})")
                    
                    # Send finalization
                    await websocket.send_text(json.dumps({
                        "type": "finalized",
                        "message": "Voice processing session completed",
                        "session_duration": time.time() - session_start_time,
                        "timestamp": int(time.time() * 1000)
                    }))
                    logger.info("📤 Session finalized")
                    
                    # Reset session state
                    audio_buffer = []
                    streaming_asr.audio_buffer.clear()
                
                else:
                    logger.warning(f"Unknown message type: {msg_type}")
                    await websocket.send_text(json.dumps({
                        "type": "error",
                        "error": f"Unknown message type: {msg_type}",
                        "timestamp": int(time.time() * 1000)
                    }))
            
            except asyncio.TimeoutError:
                logger.warning(f"WebSocket timeout for {connection_id}")
                break
            except WebSocketDisconnect:
                logger.info(f"WebSocket client disconnected: {connection_id}")
                break
            except json.JSONDecodeError as e:
                logger.error(f"Invalid JSON: {e}")
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "error": "Invalid JSON format",
                    "timestamp": int(time.time() * 1000)
                }))
            except Exception as e:
                logger.error(f"Message processing error: {e}")
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "error": str(e),
                    "timestamp": int(time.time() * 1000)
                }))
    
    except Exception as e:
        logger.error(f"WebSocket connection error: {e}")
    finally:
        # Clean up connection
        active_connections.pop(connection_id, None)
        logger.info(f"🔌 Connection {connection_id} cleaned up")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "ok",
        "models_ready": models_ready,
        "active_connections": len(active_connections),
        "timestamp": int(time.time() * 1000)
    }

@app.on_event("startup")
async def startup_event():
    """Start background tasks and pre-load models"""
    logger.info("🚀 Enhanced voice server starting - models will load on first connection")
    # Note: Not pre-loading models to avoid blocking startup
    # Models will load on first connection as needed

if __name__ == "__main__":
    logger.info("🚀 Starting enhanced voice server on port 8000...")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")