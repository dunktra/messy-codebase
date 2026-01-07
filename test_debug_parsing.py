#!/usr/bin/env python3
"""
Debug parsing test - Send intentionally malformed messages to test defensive parsing
"""
import asyncio
import websockets
import json
import base64
import logging

logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

async def test_parsing_edge_cases():
    """Test various parsing scenarios to verify defensive parsing"""
    uri = "ws://localhost:8000/voice?token=dev_token_12345&profile=cpu"
    
    try:
        logger.info("🔗 Connecting to test parsing...")
        async with websockets.connect(uri) as websocket:
            logger.info("✅ Connected")
            
            # Proper handshake first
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
            
            # Test cases to verify defensive parsing
            test_cases = [
                # Case 1: Proper audio chunk
                {
                    "name": "Proper audio chunk",
                    "message": {
                        "type": "audio_chunk", 
                        "seq": 1,
                        "pcm16": "AAAAAAAAAA==",  # Valid base64
                        "sampleRate": 16000,
                        "timeMs": 123456789
                    }
                },
                # Case 2: Double-encoded JSON (the suspected issue)
                {
                    "name": "Double-encoded JSON",
                    "raw_send": json.dumps(json.dumps({
                        "type": "audio_chunk", 
                        "seq": 2,
                        "pcm16": "BBBBBBBBBB==",
                        "sampleRate": 16000,
                        "timeMs": 123456789
                    }))
                },
                # Case 3: Missing required field
                {
                    "name": "Missing pcm16 field",
                    "message": {
                        "type": "audio_chunk",
                        "seq": 3,
                        "sampleRate": 16000,
                        "timeMs": 123456789
                        # pcm16 missing
                    }
                },
                # Case 4: Invalid JSON
                {
                    "name": "Invalid JSON",
                    "raw_send": "{'type': 'audio_chunk', 'invalid': json}"
                }
            ]
            
            for i, test_case in enumerate(test_cases, 1):
                logger.info(f"🧪 Test {i}: {test_case['name']}")
                
                try:
                    if 'raw_send' in test_case:
                        # Send raw string (for double-encoding test)
                        await websocket.send(test_case['raw_send'])
                        logger.info(f"📤 Sent raw: {test_case['raw_send'][:100]}...")
                    else:
                        # Send proper JSON
                        await websocket.send(json.dumps(test_case['message']))
                        logger.info(f"📤 Sent JSON: {test_case['message']}")
                    
                    # Wait for response
                    try:
                        response = await asyncio.wait_for(websocket.recv(), timeout=2.0)
                        response_data = json.loads(response)
                        logger.info(f"📨 Response: {response_data}")
                        
                        if response_data.get('type') == 'error':
                            logger.info(f"❌ Expected error: {response_data.get('code')} - {response_data.get('message')}")
                        else:
                            logger.info(f"✅ Success response: {response_data.get('type')}")
                            
                    except asyncio.TimeoutError:
                        logger.info("⏰ No response (expected for some tests)")
                    
                except Exception as e:
                    logger.error(f"❌ Send error: {e}")
                
                await asyncio.sleep(0.5)  # Brief pause between tests
            
            # Send EOS
            await websocket.send(json.dumps({"type": "eos"}))
            logger.info("📤 Sent EOS")
            
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")

if __name__ == "__main__":
    print("🧪 Debug Parsing Test")
    print("=" * 50)
    print("Testing defensive parsing and double-encoding scenarios")
    print("=" * 50)
    
    asyncio.run(test_parsing_edge_cases())