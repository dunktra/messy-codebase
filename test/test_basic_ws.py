#!/usr/bin/env python3
"""
Test basic WebSocket connectivity without audio chunks.
"""
import asyncio
import json
import websockets
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def test_basic_websocket():
    """Test basic WebSocket without triggering pipeline initialization."""
    try:
        uri = "ws://localhost:8000/voice?token=default_dev_token&profile=cpu"
        async with websockets.connect(uri) as websocket:
            logger.info("✅ WebSocket connected")
            
            # Send a simple test message (should get unknown_message_type error)
            test_msg = {"type": "test", "data": "hello"}
            await websocket.send(json.dumps(test_msg))
            logger.info("📤 Sent test message")
            
            try:
                response = await asyncio.wait_for(websocket.recv(), timeout=5.0)
                logger.info(f"📥 Response: {response}")
                return True
            except asyncio.TimeoutError:
                logger.error("❌ No response to test message")
                return False
                
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        return False

if __name__ == "__main__":
    success = asyncio.run(test_basic_websocket())
    logger.info(f"{'✅ SUCCESS' if success else '❌ FAILED'}")
    exit(0 if success else 1)