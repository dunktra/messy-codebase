#!/usr/bin/env python3
"""
Test B Manual - PCM Round-trip Check with synthetic audio
"""
import asyncio
import websockets
import json
import base64
import numpy as np
import time
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

async def test_b_pcm_roundtrip():
    """Test B: PCM round-trip check with synthetic audio"""
    uri = "ws://localhost:8000/voice?token=dev_token_12345&profile=cpu"
    
    try:
        logger.info("🔗 Connecting to WebSocket for Test B...")
        
        async with websockets.connect(uri) as websocket:
            logger.info("✅ Connected to WebSocket")
            
            # Send start message - Use both envelope formats for compatibility
            start_message = {
                "type": "start",
                "enable_asr": True,
                "enable_ser": False,  # Disable SER for Test B
                "sampleRate": 16000,
                "interim": True,
                # Also include nested format for server compatibility
                "features": {
                    "asr": True,
                    "ser": False,
                    "vad": True
                },
                "config": {
                    "asr_emit_partials": True
                }
            }
            
            await websocket.send(json.dumps(start_message))
            logger.info(f"📋 Sent start message: {start_message}")
            
            # Wait for handshake
            response = await asyncio.wait_for(websocket.recv(), timeout=5.0)
            handshake = json.loads(response)
            logger.info(f"🤝 Handshake response: {handshake}")
            
            # Generate synthetic audio that will show clear sample values
            logger.info("🎵 Generating synthetic audio with known sample values...")
            sample_rate = 16000
            duration = 1.0  # 1 second
            samples = int(duration * sample_rate)
            
            # Create a simple pattern: alternating positive/negative values
            # This will create clear, predictable int16 values
            audio_pattern = []
            for i in range(480):  # One chunk (30ms at 16kHz)
                if i < 240:
                    # First half: increasing positive values
                    audio_pattern.append(1000 + i * 10)
                else:
                    # Second half: decreasing negative values
                    audio_pattern.append(-1000 - (i - 240) * 10)
            
            # Convert to int16 for PCM16
            audio_chunk = np.array(audio_pattern, dtype=np.int16)
            
            logger.info(f"🔍 Generated audio chunk with {len(audio_chunk)} samples")
            logger.info(f"🔍 First 20 sample values (original): {audio_chunk[:20].tolist()}")
            logger.info(f"🔍 Audio range: [{np.min(audio_chunk)}, {np.max(audio_chunk)}]")
            
            # Convert to bytes (little-endian)
            pcm_bytes = audio_chunk.tobytes()
            
            # Encode as base64
            pcm_b64 = base64.b64encode(pcm_bytes).decode('utf-8')
            
            # Send audio chunk
            message = {
                "type": "audio_chunk",
                "seq": 1,
                "pcm16": pcm_b64,
                "sampleRate": 16000,
                "timeMs": int(time.time() * 1000),
                "nchannels": 1
            }
            
            await websocket.send(json.dumps(message))
            logger.info(f"📡 Sent audio chunk: {len(pcm_bytes)} bytes, {len(audio_chunk)} samples")
            
            # Wait for any responses and log server processing
            logger.info("⏱️ Waiting for server to process audio...")
            await asyncio.sleep(2.0)
            
            # Send EOS
            await websocket.send(json.dumps({"type": "eos"}))
            logger.info("📤 Sent EOS")
            
            # Wait for final responses
            try:
                while True:
                    response = await asyncio.wait_for(websocket.recv(), timeout=1.0)
                    data = json.loads(response)
                    logger.info(f"📨 Server response: {data}")
            except asyncio.TimeoutError:
                logger.info("⏰ No more responses from server")
            
            logger.info("✅ Test B completed successfully")
            
    except Exception as e:
        logger.error(f"❌ Test B failed: {e}")

if __name__ == "__main__":
    print("🧪 Test B - PCM Round-trip Check")
    print("=" * 50)
    print("This test sends synthetic audio with known sample values")
    print("and verifies the server can decode PCM16 correctly.")
    print("Check server logs for 'TEST_B_PCM' messages showing first 20 sample values.")
    print("=" * 50)
    
    asyncio.run(test_b_pcm_roundtrip())