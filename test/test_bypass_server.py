#!/usr/bin/env python3
"""
Test the bypass server on port 8001
"""
import asyncio
import json
import websockets
import logging
import numpy as np
import base64
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def test_bypass_server():
    """Test the bypass server."""
    logger.info("🎯 Testing bypass server...")
    
    # Generate test audio
    sample_rate = 16000
    samples = 2000
    t = np.linspace(0, samples / sample_rate, samples, False)
    audio_data = (np.sin(2 * np.pi * 440 * t) * 0.8 * 32767).astype(np.int16)
    base64_audio = base64.b64encode(audio_data.tobytes()).decode('utf-8')
    
    logger.info(f"📊 Generated audio: {samples} samples, max_amp={np.max(np.abs(audio_data))}")
    
    try:
        uri = "ws://localhost:8001/voice?token=default_dev_token"
        async with websockets.connect(uri) as websocket:
            logger.info("✅ Connected to bypass server")
            
            # Send chunk
            chunk = {
                "type": "chunk",
                "pcm16": base64_audio,
                "timeMs": int(time.time() * 1000),
                "sampleRate": sample_rate
            }
            
            await websocket.send(json.dumps(chunk))
            logger.info("📤 Sent audio chunk")
            
            # Send EOS
            await asyncio.sleep(0.5)
            await websocket.send(json.dumps({"type": "eos"}))
            logger.info("📤 Sent EOS")
            
            # Collect responses
            responses = []
            timeout_count = 0
            
            while timeout_count < 3:
                try:
                    response = await asyncio.wait_for(websocket.recv(), timeout=2.0)
                    message = json.loads(response)
                    responses.append(message)
                    
                    msg_type = message.get("type")
                    if msg_type == "asr":
                        logger.info(f"📥 ASR: '{message.get('text')}' (partial={message.get('partial')})")
                    elif msg_type == "ser":
                        logger.info(f"📥 SER: {message.get('emotion')} (confidence={message.get('confidence')})")
                    elif msg_type == "tts":
                        logger.info(f"📥 TTS: audio_len={len(message.get('audio', ''))} (final={message.get('final')})")
                    else:
                        logger.info(f"📥 Other: {message}")
                        
                except asyncio.TimeoutError:
                    timeout_count += 1
                    
            logger.info(f"🎉 Test complete: received {len(responses)} responses")
            
            # Check if we got expected responses
            asr_count = sum(1 for r in responses if r.get("type") == "asr")
            ser_count = sum(1 for r in responses if r.get("type") == "ser") 
            tts_count = sum(1 for r in responses if r.get("type") == "tts")
            
            logger.info(f"📊 Response counts: ASR={asr_count}, SER={ser_count}, TTS={tts_count}")
            
            if asr_count > 0 and ser_count > 0:
                logger.info("✅ Bypass server working correctly!")
                return True
            else:
                logger.error("❌ Bypass server not responding properly")
                return False
                
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        return False

if __name__ == "__main__":
    success = asyncio.run(test_bypass_server())
    exit(0 if success else 1)