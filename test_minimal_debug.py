#!/usr/bin/env python3
"""
Minimal test to debug consumer task and batch processing.
"""
import asyncio
import base64
import json
import logging
import numpy as np
import websockets
from websockets.exceptions import ConnectionClosed

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def test_minimal_debug():
    """Minimal test with just 2 chunks to trigger batch processing."""
    uri = "ws://127.0.0.1:8000/voice"
    
    try:
        logger.info(f"Connecting to {uri}...")
        async with websockets.connect(uri) as websocket:
            logger.info("✅ WebSocket connected successfully")
            
            # Send start message
            await websocket.send(json.dumps({
                "type": "start",
                "asr": True,
                "ser": True, 
                "interim": True,
                "sampleRate": 16000
            }))
            logger.info("📤 Sent start message")
            
            # Wait a moment for setup
            await asyncio.sleep(2)
            
            # Send exactly 2 chunks to trigger batch processing
            sample_rate = 16000
            chunk_samples = 320  # 20ms at 16kHz
            
            for seq in range(1, 3):  # Only 2 chunks
                # Generate simple sine wave
                t = np.linspace(0, 0.02, chunk_samples, False)
                audio_data = 0.5 * np.sin(2 * np.pi * 440 * t)  # 440Hz sine
                
                # Convert to int16 PCM
                audio_int16 = (audio_data * 32767).astype(np.int16)
                audio_bytes = audio_int16.tobytes()
                
                message = {
                    "type": "audio_chunk",
                    "seq": seq,
                    "pcm16": base64.b64encode(audio_bytes).decode('utf-8'),
                    "sampleRate": sample_rate,
                    "timeMs": seq * 20
                }
                
                await websocket.send(json.dumps(message))
                logger.info(f"📤 Sent chunk {seq} ({len(audio_bytes)} bytes)")
                
                # Short delay
                await asyncio.sleep(0.1)
            
            # Wait for processing
            logger.info("⏳ Waiting for batch processing...")
            await asyncio.sleep(5)
            
            # Send EOS
            await websocket.send(json.dumps({"type": "eos"}))
            logger.info("📤 Sent EOS")
            
            # Wait for final processing
            await asyncio.sleep(3)
            
            logger.info("✅ Test completed")
            
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")

if __name__ == "__main__":
    asyncio.run(test_minimal_debug())