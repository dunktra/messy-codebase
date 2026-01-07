#!/usr/bin/env python3
"""
Integration test for comprehensive protocol fixes.
Tests handshake, audio processing, and message routing.
"""
import asyncio
import json
import logging
import websockets
import base64
import time
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

WS_URL = "ws://localhost:8000/voice?token=dev_token_12345&profile=cpu"

async def test_protocol_compliance():
    """Test the complete protocol implementation."""
    logger.info("🧪 Starting protocol compliance test...")
    
    try:
        # Connect to WebSocket
        async with websockets.connect(WS_URL) as websocket:
            logger.info("✅ WebSocket connected")
            
            # Test 1: Send start handshake
            start_message = {
                "type": "start",
                "format": "pcm16",
                "sampleRate": 16000,
                "channels": 1,
                "features": {
                    "asr": {"enabled": True, "interim": True, "intervalMs": 350},
                    "ser": {"enabled": True, "minVoicedMs": 800, "intervalMs": 700},
                    "tts": {"enabled": False}
                }
            }
            
            await websocket.send(json.dumps(start_message))
            logger.info("📤 START handshake sent")
            
            # Test 2: Send synthetic audio chunks
            sample_rate = 16000
            chunk_duration_ms = 100  # 100ms chunks
            samples_per_chunk = (sample_rate * chunk_duration_ms) // 1000
            
            asr_events = 0
            ser_events = 0
            heartbeat_events = 0
            
            # Generate 3 seconds of synthetic speech-like audio
            for chunk_num in range(30):  # 30 chunks = 3 seconds
                # Generate synthetic audio with voice-like characteristics
                t = np.linspace(0, chunk_duration_ms/1000, samples_per_chunk)
                frequency = 200 + 50 * np.sin(2 * np.pi * 0.5 * chunk_num * chunk_duration_ms / 1000)  # Varying pitch
                audio_data = 0.1 * np.sin(2 * np.pi * frequency * t)  # Voice-like amplitude
                
                # Convert to PCM16
                pcm16_data = (audio_data * 32767).astype(np.int16).tobytes()
                pcm16_b64 = base64.b64encode(pcm16_data).decode('ascii')
                
                # Send audio chunk
                chunk_message = {
                    "type": "audio_chunk",
                    "seq": chunk_num + 1,
                    "pcm16": pcm16_b64,
                    "timeMs": int(time.time() * 1000),
                    "sampleRate": sample_rate
                }
                
                await websocket.send(json.dumps(chunk_message))
                logger.debug(f"📤 Audio chunk {chunk_num + 1}/30 sent")
                
                # Check for immediate responses
                try:
                    response = await asyncio.wait_for(websocket.recv(), timeout=0.1)
                    msg = json.loads(response)
                    logger.info(f"📥 Received: {msg['type']}")
                    
                    if msg['type'] == 'asr_interim':
                        asr_events += 1
                        logger.info(f"✅ ASR interim #{asr_events}: '{msg.get('text', '')}' audioMs={msg.get('audioMs')} model={msg.get('model')} device={msg.get('device')}")
                    elif msg['type'] == 'asr_final':
                        asr_events += 1
                        logger.info(f"✅ ASR final #{asr_events}: '{msg.get('text', '')}' audioMs={msg.get('audioMs')} model={msg.get('model')} device={msg.get('device')}")
                    elif msg['type'] == 'ser':
                        ser_events += 1
                        logger.info(f"✅ SER #{ser_events}: {msg.get('emotion')} confidence={msg.get('confidence')} model={msg.get('model')} device={msg.get('device')}")
                    elif msg['type'] == 'heartbeat':
                        heartbeat_events += 1
                        stats = msg.get('stats', {})
                        logger.info(f"💓 Heartbeat #{heartbeat_events}: chunks={stats.get('chunksIn')}, asr_events={stats.get('asrEventsOut')}, ser_events={stats.get('serEventsOut')}")
                        
                except asyncio.TimeoutError:
                    pass  # No immediate response
                
                # Small delay between chunks
                await asyncio.sleep(0.1)
            
            # Test 3: Send EOS and wait for final results
            eos_message = {"type": "eos"}
            await websocket.send(json.dumps(eos_message))
            logger.info("📤 EOS sent")
            
            # Wait for final responses
            final_responses = 0
            while final_responses < 5:  # Wait for up to 5 final responses
                try:
                    response = await asyncio.wait_for(websocket.recv(), timeout=2.0)
                    msg = json.loads(response)
                    logger.info(f"📥 Final response: {msg['type']}")
                    
                    if msg['type'] == 'asr_final':
                        logger.info(f"✅ Final ASR: '{msg.get('text', '')}' model={msg.get('model')} device={msg.get('device')}")
                    elif msg['type'] == 'ser':
                        logger.info(f"✅ Final SER: {msg.get('emotion')} confidence={msg.get('confidence')} reason={msg.get('reason')}")
                        
                    final_responses += 1
                    
                except asyncio.TimeoutError:
                    logger.info("⏰ Timeout waiting for final responses")
                    break
            
            # Test results
            logger.info(f"\n🧪 TEST RESULTS:")
            logger.info(f"✅ ASR events received: {asr_events}")
            logger.info(f"✅ SER events received: {ser_events}")
            logger.info(f"✅ Heartbeat events received: {heartbeat_events}")
            
            # Verify protocol compliance
            success = True
            
            if asr_events == 0:
                logger.error("❌ FAIL: No ASR events received")
                success = False
            else:
                logger.info("✅ PASS: ASR events received")
                
            if ser_events == 0:
                logger.error("❌ FAIL: No SER events received")
                success = False
            else:
                logger.info("✅ PASS: SER events received")
                
            if heartbeat_events == 0:
                logger.warning("⚠️ WARN: No heartbeat events received")
            else:
                logger.info("✅ PASS: Heartbeat events received")
            
            if success:
                logger.info("🎉 PROTOCOL COMPLIANCE TEST PASSED!")
                return True
            else:
                logger.error("💥 PROTOCOL COMPLIANCE TEST FAILED!")
                return False
                
    except Exception as e:
        logger.error(f"❌ Test failed with exception: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

if __name__ == "__main__":
    success = asyncio.run(test_protocol_compliance())
    exit(0 if success else 1)