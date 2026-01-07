#!/usr/bin/env python3
"""
Debug script to test WebSocket with 512-sample chunks (32ms) that VAD expects.
"""
import asyncio
import json
import websockets
import base64
import logging
import time
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def test_websocket_with_small_chunks():
    """Test WebSocket server with 512-sample chunks."""
    
    # Generate multiple 512-sample chunks (32ms each at 16kHz)
    sample_rate = 16000
    chunk_samples = 512  # Exactly what VAD expects
    frequency = 440.0
    
    # Create 5 chunks for a total of ~160ms of audio
    chunks = []
    for i in range(5):
        t = np.linspace(0, chunk_samples / sample_rate, chunk_samples, False)
        audio_data = np.sin(2 * np.pi * frequency * t) * 0.5  # 50% volume
        pcm16_data = (audio_data * 32767).astype(np.int16).tobytes()
        pcm16_b64 = base64.b64encode(pcm16_data).decode('utf-8')
        chunks.append(pcm16_b64)
    
    logger.info(f"Generated {len(chunks)} chunks of {chunk_samples} samples each")
    logger.info(f"Each chunk: {len(chunks[0])} chars base64, {chunk_samples * 2} bytes PCM16")
    
    try:
        # Connect to WebSocket with authentication
        uri = "ws://localhost:8000/voice?token=default_dev_token&profile=cpu"
        logger.info(f"Connecting to: {uri}")
        
        async with websockets.connect(uri) as websocket:
            logger.info("✅ WebSocket connected successfully")
            
            # Send multiple small chunks
            timestamp_ms = int(time.time() * 1000)
            
            for i, chunk_b64 in enumerate(chunks):
                chunk_message = {
                    "type": "chunk",
                    "pcm16": chunk_b64,
                    "timeMs": timestamp_ms + (i * 32),  # 32ms apart
                    "sampleRate": 16000
                }
                
                logger.info(f"📤 Sending chunk {i+1}/{len(chunks)} (32ms, 512 samples)")
                await websocket.send(json.dumps(chunk_message))
                
                # Small delay between chunks
                await asyncio.sleep(0.01)
            
            # Send EOS
            eos_message = {"type": "eos"}
            logger.info("📤 Sending EOS message")
            await websocket.send(json.dumps(eos_message))
            logger.info("✅ All messages sent successfully")
            
            # Wait for responses
            logger.info("⏳ Waiting for server responses...")
            timeout_seconds = 20
            start_time = time.time()
            response_count = 0
            
            try:
                while time.time() - start_time < timeout_seconds:
                    try:
                        message = await asyncio.wait_for(websocket.recv(), timeout=3.0)
                        response_count += 1
                        
                        try:
                            parsed = json.loads(message)
                            msg_type = parsed.get('type', 'unknown')
                            
                            if msg_type == 'asr':
                                text = parsed.get('text', '')
                                partial = parsed.get('partial', False)
                                logger.info(f"📥 ASR response #{response_count}: '{text}' (partial={partial})")
                            elif msg_type == 'ser':
                                emotion = parsed.get('emotion', '')
                                confidence = parsed.get('confidence', 0)
                                logger.info(f"📥 SER response #{response_count}: {emotion} (confidence={confidence:.2f})")
                            elif msg_type == 'tts':
                                audio_len = len(parsed.get('audio', ''))
                                final = parsed.get('final', False)
                                logger.info(f"📥 TTS response #{response_count}: audio_len={audio_len} (final={final})")
                            else:
                                logger.info(f"📥 Server response #{response_count}: {msg_type} - {parsed}")
                        except json.JSONDecodeError:
                            logger.info(f"📥 Server response #{response_count}: {message}")
                            
                    except asyncio.TimeoutError:
                        elapsed = time.time() - start_time
                        logger.info(f"⏳ No response in 3s (total elapsed: {elapsed:.1f}s, responses: {response_count})")
                        if response_count > 0:
                            break  # We got some responses, might be done
                            
            except websockets.exceptions.ConnectionClosed as e:
                logger.error(f"❌ WebSocket connection closed: code={e.code}, reason={e.reason}")
                
            logger.info(f"🎯 Test complete: received {response_count} responses in {time.time() - start_time:.1f}s")
            
    except websockets.exceptions.InvalidStatusCode as e:
        logger.error(f"❌ WebSocket connection failed: {e.status_code} - {e}")
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")

if __name__ == "__main__":
    asyncio.run(test_websocket_with_small_chunks())