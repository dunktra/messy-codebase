#!/usr/bin/env python3
"""
Minimal working voice server that processes audio chunks without hanging.
Use this as a temporary replacement while debugging the main pipeline.
"""
import asyncio
import json
import base64
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Query
import uvicorn
import logging
import time
from typing import Optional

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(title="Minimal Voice Server")

# Simple global state
models_ready = False
vad_model = None
whisper_model = None

async def load_models():
    """Load models with proper error handling."""
    global models_ready, vad_model, whisper_model
    
    if models_ready:
        return True
        
    try:
        logger.info("🔧 Loading VAD model...")
        import torch
        vad_model, utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            onnx=False
        )
        logger.info("✅ VAD model loaded")
        
        logger.info("🔧 Loading ASR model...")
        from faster_whisper import WhisperModel
        whisper_model = WhisperModel('tiny', device='cpu', compute_type='int8')
        logger.info("✅ ASR model loaded")
        
        models_ready = True
        logger.info("🎉 All models ready")
        return True
        
    except Exception as e:
        logger.error(f"❌ Model loading failed: {e}")
        return False

def process_vad(audio_data: np.ndarray, threshold: float = 0.01) -> tuple[bool, float]:
    """Process VAD on audio data."""
    try:
        if vad_model is None:
            return True, 1.0  # Fallback: assume speech
            
        # Split into 512-sample chunks for VAD
        chunk_size = 512
        max_prob = 0.0
        
        for i in range(0, len(audio_data), chunk_size):
            chunk = audio_data[i:i+chunk_size]
            
            # Pad if necessary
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
        return True, 1.0  # Fallback

def process_asr(audio_data: np.ndarray) -> Optional[str]:
    """Process ASR on audio data."""
    try:
        if whisper_model is None or len(audio_data) < 1600:  # Less than 100ms
            return None
            
        # Whisper expects float32 between -1 and 1
        audio_float = audio_data.astype(np.float32) / 32768.0
        
        segments, info = whisper_model.transcribe(audio_float, language='en')
        
        # Get text from segments
        text_parts = []
        for segment in segments:
            if segment.text.strip():
                text_parts.append(segment.text.strip())
        
        if text_parts:
            return ' '.join(text_parts)
        return None
        
    except Exception as e:
        logger.error(f"ASR processing failed: {e}")
        return None

@app.websocket("/voice")
async def websocket_voice_endpoint(
    websocket: WebSocket,
    token: Optional[str] = Query(None),
    profile: str = Query("cpu")
):
    """WebSocket endpoint for real-time voice processing."""
    connection_id = f"conn_{int(time.time() * 1000)}"
    
    try:
        # Accept connection
        await websocket.accept()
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
        
        # Track accumulated audio for ASR
        accumulated_audio = []
        
        # Message loop
        while True:
            try:
                # Receive message
                data = await websocket.receive_text()
                message = json.loads(data)
                msg_type = message.get("type")
                
                if msg_type in ["chunk", "audio_chunk", "audio"]:
                    # Process audio chunk - handle both old and new formats
                    if msg_type == "audio":
                        pcm16_b64 = message.get("data", "")
                    else:
                        pcm16_b64 = message.get("pcm16", "")
                    
                    sample_rate = message.get("sampleRate", 16000)
                    timestamp_ms = message.get("timeMs", int(time.time() * 1000))
                    
                    logger.info(f"📥 Audio chunk: {len(pcm16_b64)} chars base64, sampleRate={sample_rate}")
                    
                    # Decode audio
                    try:
                        pcm16_data = base64.b64decode(pcm16_b64)
                        audio_int16 = np.frombuffer(pcm16_data, dtype=np.int16)
                        audio_float = audio_int16.astype(np.float32) / 32768.0
                        
                        max_amplitude = np.max(np.abs(audio_float))
                        logger.info(f"🎙️ Audio: {len(audio_int16)} samples, max_amp={max_amplitude:.3f}")
                        
                        # Process VAD
                        is_speech, vad_confidence = process_vad(audio_float)
                        logger.info(f"🎙️ VAD: is_speech={is_speech}, confidence={vad_confidence:.3f}")
                        
                        if is_speech:
                            # Add to accumulated audio
                            accumulated_audio.append(audio_int16)
                            
                            # Process ASR if we have enough audio (>= 1 second)
                            total_samples = sum(len(chunk) for chunk in accumulated_audio)
                            if total_samples >= 16000:  # 1 second at 16kHz
                                combined_audio = np.concatenate(accumulated_audio)
                                
                                # Get ASR result
                                asr_text = process_asr(combined_audio)
                                if asr_text:
                                    await websocket.send_text(json.dumps({
                                        "type": "asr",
                                        "text": asr_text,
                                        "partial": True
                                    }))
                                    logger.info(f"📤 ASR: '{asr_text}' (partial)")
                                
                                # Send emotion (simple amplitude-based)
                                emotion = "happy" if max_amplitude > 0.3 else "neutral"
                                await websocket.send_text(json.dumps({
                                    "type": "ser",
                                    "emotion": emotion,
                                    "confidence": min(max_amplitude * 2, 1.0)
                                }))
                                logger.info(f"📤 SER: {emotion}")
                                
                                # Keep only last 0.5 seconds of audio
                                keep_samples = 8000  # 0.5 seconds
                                if len(combined_audio) > keep_samples:
                                    remaining = combined_audio[-keep_samples:]
                                    accumulated_audio = [remaining]
                        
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
                    logger.info(f"   ASR: {asr_enabled}, SER: {ser_enabled}, interim: {interim_enabled}")
                    # Send acknowledgment
                    await websocket.send_text(json.dumps({
                        "type": "ready",
                        "message": "Ready to receive audio",
                        "timestamp": int(time.time() * 1000)
                    }))

                elif msg_type == "eos":
                    logger.info("🎯 EOS received")
                    
                    # Process final ASR if we have accumulated audio
                    if accumulated_audio:
                        combined_audio = np.concatenate(accumulated_audio)
                        final_text = process_asr(combined_audio)
                        
                        if final_text:
                            await websocket.send_text(json.dumps({
                                "type": "asr",
                                "text": final_text,
                                "partial": False
                            }))
                            logger.info(f"📤 Final ASR: '{final_text}'")
                            
                            # Send final emotion
                            await websocket.send_text(json.dumps({
                                "type": "ser",
                                "emotion": "satisfied",
                                "confidence": 0.8
                            }))
                            
                            # Send mock TTS
                            mock_tts = base64.b64encode(b"mock_tts_audio_data").decode()
                            await websocket.send_text(json.dumps({
                                "type": "tts",
                                "audio": mock_tts,
                                "final": True
                            }))
                            logger.info("📤 Sent final ASR+SER+TTS")
                    
                    # Send finalization acknowledgment
                    await websocket.send_text(json.dumps({
                        "type": "finalized",
                        "message": "Stream processing completed",
                        "timestamp": int(time.time() * 1000)
                    }))
                    logger.info("📤 Sent finalization acknowledgment")
                    
                    # Reset accumulated audio
                    accumulated_audio = []
                
                else:
                    # Unknown message type
                    await websocket.send_text(json.dumps({
                        "type": "error",
                        "code": "unknown_message_type",
                        "message": f"Unknown message type: {msg_type}",
                        "timestamp": int(time.time() * 1000)
                    }))
            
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

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "ok",
        "models_ready": models_ready,
        "timestamp": int(time.time() * 1000)
    }

if __name__ == "__main__":
    logger.info("🚀 Starting minimal voice server on port 8000...")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")