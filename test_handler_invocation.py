#!/usr/bin/env python3
"""
Quick test to verify if the WebSocket handler function is being invoked.
"""
import asyncio
import websockets
import json
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

async def test_handler_invocation():
    """Test if the WebSocket handler is called by making a simple connection."""
    uri = "ws://localhost:8000/voice?token=dev_token_12345&profile=cpu"
    
    try:
        logger.info(f"🔗 Connecting to {uri}")
        
        async with websockets.connect(uri) as websocket:
            logger.info("✅ Connected to WebSocket")
            
            # Send start message
            start_message = {
                "type": "start",
                "enable_asr": True,
                "enable_ser": True,
                "sampleRate": 16000,
                "interim": True
            }
            
            await websocket.send(json.dumps(start_message))
            logger.info(f"📋 Sent start message: {start_message}")
            
            # Wait for response
            try:
                response = await asyncio.wait_for(websocket.recv(), timeout=5.0)
                data = json.loads(response)
                logger.info(f"📨 Received response: {data}")
                
                if data.get("type") == "handshake_ack":
                    logger.info("✅ SUCCESS: Handler function was called and handshake_ack received!")
                    return True
                else:
                    logger.warning(f"⚠️ Unexpected response type: {data.get('type')}")
                    return False
                    
            except asyncio.TimeoutError:
                logger.error("❌ TIMEOUT: No response received within 5 seconds")
                return False
                
    except Exception as e:
        logger.error(f"❌ Connection failed: {e}")
        return False

async def main():
    """Main test function."""
    print("🧪 Testing WebSocket Handler Invocation")
    print("=" * 50)
    
    success = await test_handler_invocation()
    
    if success:
        print("✅ RESULT: Handler function is being called correctly!")
    else:
        print("❌ RESULT: Handler function is NOT being called or not responding!")
        
    print("=" * 50)

if __name__ == "__main__":
    asyncio.run(main())