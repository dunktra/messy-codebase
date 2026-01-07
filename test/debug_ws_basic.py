#!/usr/bin/env python3
"""
Basic WebSocket test to verify message reception.
"""
import asyncio
import json
import websockets
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def test_basic_websocket():
    """Test basic WebSocket connection and message sending."""
    try:
        uri = "ws://localhost:8000/voice?token=default_dev_token&profile=cpu"
        logger.info(f"Connecting to: {uri}")
        
        async with websockets.connect(uri) as websocket:
            logger.info("✅ WebSocket connected successfully")
            
            # Send a simple test message (not audio)
            test_message = {"type": "test", "message": "hello"}
            logger.info(f"📤 Sending test message: {test_message}")
            await websocket.send(json.dumps(test_message))
            
            # Wait briefly for any response
            try:
                response = await asyncio.wait_for(websocket.recv(), timeout=2.0)
                logger.info(f"📥 Received response: {response}")
            except asyncio.TimeoutError:
                logger.info("⏳ No response to test message")
            
            # Send EOS
            eos_message = {"type": "eos"}
            logger.info(f"📤 Sending EOS: {eos_message}")
            await websocket.send(json.dumps(eos_message))
            
            # Wait for response
            try:
                response = await asyncio.wait_for(websocket.recv(), timeout=5.0)
                logger.info(f"📥 Received EOS response: {response}")
            except asyncio.TimeoutError:
                logger.info("⏳ No response to EOS message")
                
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")

if __name__ == "__main__":
    asyncio.run(test_basic_websocket())