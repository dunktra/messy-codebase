#!/usr/bin/env python3
"""
Debug script to test server-side WebSocket audio processing pipeline.
"""
import asyncio
import json
import websockets
import base64
import logging
import time

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def test_websocket_server():
    """Test WebSocket server with real audio data."""
    
    # Generate test PCM16 audio data (1 second of 440Hz tone at 16kHz)
    import numpy as np
    sample_rate = 16000
    duration = 1.0
    frequency = 440.0
    
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    audio_data = np.sin(2 * np.pi * frequency * t) * 0.3  # 30% volume
    pcm16_data = (audio_data * 32767).astype(np.int16).tobytes()
    pcm16_b64 = base64.b64encode(pcm16_data).decode('utf-8')
    
    logger.info(f"Generated test audio: {len(pcm16_data)} bytes PCM16, {len(pcm16_b64)} chars base64")
    
    try:
        # Connect to WebSocket with authentication
        uri = "ws://localhost:8000/voice?token=default_dev_token&profile=cpu"
        logger.info(f"Connecting to: {uri}")
        
        async with websockets.connect(uri) as websocket:
            logger.info("✅ WebSocket connected successfully")
            
            # Send audio chunk
            chunk_message = {
                "type": "chunk",
                "pcm16": pcm16_b64,
                "timeMs": int(time.time() * 1000),
                "sampleRate": 16000
            }
            
            logger.info(f"📤 Sending audio chunk message (pcm16_length={len(pcm16_b64)})")
            await websocket.send(json.dumps(chunk_message))
            logger.info("✅ Audio chunk sent successfully")
            
            # Send EOS
            eos_message = {"type": "eos"}
            logger.info("📤 Sending EOS message")
            await websocket.send(json.dumps(eos_message))
            logger.info("✅ EOS sent successfully")
            
            # Wait for responses with timeout
            logger.info("⏳ Waiting for server responses...")
            timeout_seconds = 15
            start_time = time.time()
            response_count = 0
            
            try:
                while time.time() - start_time < timeout_seconds:
                    try:
                        # Set a shorter timeout for individual message receives
                        message = await asyncio.wait_for(websocket.recv(), timeout=2.0)
                        response_count += 1
                        
                        try:
                            parsed = json.loads(message)
                            msg_type = parsed.get('type', 'unknown')
                            logger.info(f"📥 Server response #{response_count}: {msg_type} - {parsed}")
                        except json.JSONDecodeError:
                            logger.info(f"📥 Server response #{response_count}: {message}")
                            
                    except asyncio.TimeoutError:
                        # Check if we've gotten any responses
                        elapsed = time.time() - start_time
                        logger.info(f"⏳ No response in 2s (total elapsed: {elapsed:.1f}s, responses: {response_count})")
                        if response_count > 0:
                            break  # We got some responses, server might be done
                            
            except websockets.exceptions.ConnectionClosed as e:
                logger.error(f"❌ WebSocket connection closed: code={e.code}, reason={e.reason}")
                
            logger.info(f"🎯 Test complete: received {response_count} responses in {time.time() - start_time:.1f}s")
            
    except websockets.exceptions.InvalidStatusCode as e:
        logger.error(f"❌ WebSocket connection failed: {e.status_code} - {e}")
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")

if __name__ == "__main__":
    asyncio.run(test_websocket_server())