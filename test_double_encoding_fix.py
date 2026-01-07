#!/usr/bin/env python3
"""
Test that double-encoding fix works with valid PCM16 data
"""
import asyncio
import websockets
import json
import base64
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

async def test_double_encoding_with_valid_pcm():
    """Test double-encoding fix with valid PCM16 audio data"""
    uri = "ws://localhost:8000/voice?token=dev_token_12345&profile=cpu"
    
    try:
        logger.info("🔗 Testing double-encoding fix with valid PCM...")
        async with websockets.connect(uri) as websocket:
            logger.info("✅ Connected")
            
            # Proper handshake
            start_msg = {
                "type": "start",
                "enable_asr": True,
                "enable_ser": False,
                "sampleRate": 16000,
                "interim": True
            }
            await websocket.send(json.dumps(start_msg))
            response = await websocket.recv()
            logger.info(f"🤝 Handshake: {json.loads(response).get('type')}")
            
            # Create valid PCM16 audio data (480 samples = 30ms at 16kHz)
            audio_pattern = np.array([1000, -1000] * 240, dtype=np.int16)  # Even length
            pcm16_b64 = base64.b64encode(audio_pattern.tobytes()).decode('ascii')
            
            # Test cases
            test_cases = [
                {
                    "name": "Normal single-encoded JSON",
                    "send_as_json": True,
                    "message": {
                        "type": "audio_chunk",
                        "seq": 1,
                        "pcm16": pcm16_b64,
                        "sampleRate": 16000,
                        "timeMs": 1000
                    }
                },
                {
                    "name": "Double-encoded JSON (the fix)",
                    "send_as_json": False,
                    "raw_message": json.dumps(json.dumps({
                        "type": "audio_chunk",
                        "seq": 2,
                        "pcm16": pcm16_b64,
                        "sampleRate": 16000,
                        "timeMs": 2000
                    }))
                }
            ]
            
            for i, test_case in enumerate(test_cases, 1):
                logger.info(f"🧪 Test {i}: {test_case['name']}")
                
                try:
                    if test_case.get('send_as_json', True):
                        await websocket.send(json.dumps(test_case['message']))
                        logger.info(f"📤 Sent normal JSON: seq={test_case['message']['seq']}")
                    else:
                        await websocket.send(test_case['raw_message'])
                        logger.info(f"📤 Sent double-encoded JSON: {test_case['raw_message'][:80]}...")
                    
                    # Wait for response
                    try:
                        response = await asyncio.wait_for(websocket.recv(), timeout=3.0)
                        response_data = json.loads(response)
                        
                        if response_data.get('type') == 'error':
                            logger.error(f"❌ Error: {response_data.get('code')} - {response_data.get('message')}")
                        else:
                            logger.info(f"✅ Success: {response_data.get('type')}")
                            
                    except asyncio.TimeoutError:
                        logger.info("⏰ No immediate response (expected for successful audio chunks)")
                    
                except Exception as e:
                    logger.error(f"❌ Send error: {e}")
                
                await asyncio.sleep(0.5)
            
            # Send EOS
            await websocket.send(json.dumps({"type": "eos"}))
            logger.info("📤 Sent EOS")
            
            # Wait for EOS response
            try:
                eos_response = await asyncio.wait_for(websocket.recv(), timeout=2.0)
                eos_data = json.loads(eos_response)
                logger.info(f"📨 EOS Response: {eos_data}")
            except asyncio.TimeoutError:
                logger.info("⏰ No EOS response")
            
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")

if __name__ == "__main__":
    print("🧪 Double-Encoding Fix Test with Valid PCM16")
    print("=" * 60)
    print("Testing that our double-encoding fix works with valid audio data")
    print("=" * 60)
    
    asyncio.run(test_double_encoding_with_valid_pcm())