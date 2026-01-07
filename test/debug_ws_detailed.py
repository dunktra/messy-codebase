#!/usr/bin/env python3
"""
Detailed WebSocket test to capture any connection issues.
"""
import asyncio
import json
import websockets
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def test_websocket_detailed():
    """Test WebSocket with detailed connection monitoring."""
    try:
        uri = "ws://localhost:8000/voice?token=default_dev_token&profile=cpu"
        logger.info(f"Connecting to: {uri}")
        
        websocket = await websockets.connect(uri)
        logger.info("✅ WebSocket connected successfully")
        
        try:
            # Test message first
            test_message = {"type": "test", "data": "hello"}
            logger.info(f"📤 Sending test message: {test_message}")
            await websocket.send(json.dumps(test_message))
            
            try:
                response = await asyncio.wait_for(websocket.recv(), timeout=3.0)
                logger.info(f"📥 Test response: {response}")
            except asyncio.TimeoutError:
                logger.warning("⏳ No response to test message")
            
            # Send EOS message
            eos_message = {"type": "eos"}
            logger.info(f"📤 Sending EOS message: {eos_message}")
            await websocket.send(json.dumps(eos_message))
            logger.info("✅ EOS message sent successfully")
            
            # Monitor for responses or connection closure
            responses = 0
            timeout_count = 0
            
            while timeout_count < 3:  # Try 3 times with 5s timeout each
                try:
                    response = await asyncio.wait_for(websocket.recv(), timeout=5.0)
                    responses += 1
                    logger.info(f"📥 EOS response #{responses}: {response}")
                except asyncio.TimeoutError:
                    timeout_count += 1
                    logger.info(f"⏳ No response (timeout #{timeout_count}/3)")
                    
            if responses == 0:
                logger.error("❌ No responses received to EOS message")
            else:
                logger.info(f"✅ Received {responses} responses")
                
        except websockets.exceptions.ConnectionClosed as e:
            logger.error(f"❌ Connection closed during test: code={e.code}, reason={e.reason}")
        except Exception as e:
            logger.error(f"❌ Error during message exchange: {e}")
            
        finally:
            # Check connection state
            logger.info(f"🔍 Connection state: {websocket.state}")
            if not websocket.closed:
                await websocket.close()
                
    except websockets.exceptions.InvalidStatusCode as e:
        logger.error(f"❌ WebSocket connection failed: {e.status_code} - {e}")
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")

if __name__ == "__main__":
    asyncio.run(test_websocket_detailed())