#!/usr/bin/env python3
"""
EOS test with longer wait to see initialization logs.
"""
import asyncio
import json
import websockets
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def test_eos_long_wait():
    """Test EOS with very long wait to see server initialization."""
    try:
        uri = "ws://localhost:8000/voice?token=default_dev_token&profile=cpu"
        logger.info(f"Connecting to: {uri}")
        
        async with websockets.connect(uri) as websocket:
            logger.info("✅ WebSocket connected successfully")
            
            # Send EOS immediately to trigger pipeline initialization
            eos_message = {"type": "eos"}
            logger.info(f"📤 Sending EOS: {eos_message}")
            await websocket.send(json.dumps(eos_message))
            
            # Wait for response with very long timeout
            logger.info("⏳ Waiting for server response (this may trigger pipeline initialization)...")
            try:
                response = await asyncio.wait_for(websocket.recv(), timeout=120.0)
                logger.info(f"📥 Received EOS response: {response}")
            except asyncio.TimeoutError:
                logger.info("⏳ No response after 120 seconds")
                
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")

if __name__ == "__main__":
    asyncio.run(test_eos_long_wait())