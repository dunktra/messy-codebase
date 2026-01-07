#!/usr/bin/env python3
"""
Simple connection test
"""
import asyncio
import websockets
import json

async def test_connection():
    uri = "ws://localhost:8000/voice?token=dev_token_12345&profile=cpu"
    try:
        print("Attempting connection...")
        async with websockets.connect(uri) as websocket:
            print("✅ Connected successfully")
            
            # Send start message
            start_msg = {
                "type": "start",
                "enable_asr": True,
                "enable_ser": True,
                "interim": True,
                "sampleRate": 16000
            }
            await websocket.send(json.dumps(start_msg))
            print("📤 Sent start message")
            
            # Wait for response
            response = await asyncio.wait_for(websocket.recv(), timeout=5)
            data = json.loads(response)
            print(f"📨 Received: {data}")
            
    except Exception as e:
        print(f"❌ Failed: {e}")

if __name__ == "__main__":
    asyncio.run(test_connection())