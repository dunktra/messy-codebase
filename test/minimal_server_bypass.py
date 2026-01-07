#!/usr/bin/env python3
"""
Minimal server bypass to force-load models and respond to WebSocket chunks.
Use this if the main server is hanging during initialization.
"""
import asyncio
import json
from fastapi import FastAPI, WebSocket
import uvicorn
import logging
import base64
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

# Simple in-memory model loading
models_loaded = False

async def load_models():
    """Load models safely with timeouts."""
    global models_loaded
    try:
        logger.info("🔧 Loading minimal models...")
        
        # Test VAD loading
        import torch
        model, utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            onnx=False
        )
        logger.info("✅ VAD model loaded")
        
        # Test ASR loading
        from faster_whisper import WhisperModel
        whisper_model = WhisperModel('tiny', device='cpu', compute_type='int8')
        logger.info("✅ ASR model loaded")
        
        models_loaded = True
        logger.info("🎉 All models loaded successfully")
        return True
        
    except Exception as e:
        logger.error(f"❌ Model loading failed: {e}")
        return False

@app.websocket("/voice")
async def websocket_endpoint(websocket: WebSocket, token: str = "default_dev_token"):
    """Minimal WebSocket endpoint for testing."""
    await websocket.accept()
    logger.info("✅ WebSocket connected")
    
    # Ensure models are loaded
    if not models_loaded:
        logger.info("🔧 Loading models...")
        success = await asyncio.wait_for(load_models(), timeout=60.0)
        if not success:
            await websocket.send_text(json.dumps({
                "type": "error",
                "error": "Model loading failed",
                "timestamp": int(asyncio.get_event_loop().time() * 1000)
            }))
            return
    
    try:
        while True:
            # Receive message
            data = await websocket.receive_text()
            message = json.loads(data)
            msg_type = message.get("type")
            
            logger.info(f"📥 Received: {msg_type}")
            
            if msg_type == "chunk":
                # Decode and analyze audio
                pcm16_data = base64.b64decode(message["pcm16"])
                audio_array = np.frombuffer(pcm16_data, dtype=np.int16)
                max_amp = np.max(np.abs(audio_array)) / 32768.0
                
                logger.info(f"🎙️ Audio: {len(audio_array)} samples, max_amp={max_amp:.3f}")
                
                # Simulate VAD
                is_speech = max_amp > 0.1
                
                if is_speech:
                    # Send ASR response
                    await websocket.send_text(json.dumps({
                        "type": "asr",
                        "text": f"Detected audio with amplitude {max_amp:.3f}",
                        "partial": True
                    }))
                    
                    # Send SER response
                    await websocket.send_text(json.dumps({
                        "type": "ser",
                        "emotion": "happy" if max_amp > 0.5 else "neutral",
                        "confidence": min(max_amp * 2, 1.0)
                    }))
                    
                    logger.info(f"📤 Sent ASR+SER responses")
                
            elif msg_type == "eos":
                logger.info("🎯 EOS received")
                
                # Send final responses
                await websocket.send_text(json.dumps({
                    "type": "asr",
                    "text": "Final transcription complete",
                    "partial": False
                }))
                
                await websocket.send_text(json.dumps({
                    "type": "ser", 
                    "emotion": "satisfied",
                    "confidence": 0.9
                }))
                
                # Send TTS response (mock)
                mock_tts = base64.b64encode(b"mock_audio_data").decode()
                await websocket.send_text(json.dumps({
                    "type": "tts",
                    "audio": mock_tts,
                    "final": True
                }))
                
                logger.info("📤 Sent final ASR+SER+TTS responses")
                
    except Exception as e:
        logger.error(f"❌ WebSocket error: {e}")
        
if __name__ == "__main__":
    logger.info("🚀 Starting minimal bypass server on port 8001...")
    uvicorn.run(app, host="127.0.0.1", port=8001)