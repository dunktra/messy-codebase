#!/usr/bin/env python3
"""
Quick WebSocket test for minimal server
"""
import asyncio
import websockets
import json
import time

async def test_minimal_ws():
    uri = "ws://localhost:8000/voice?token=test_token&profile=cpu"
    
    try:
        print(f"🔌 Connecting to {uri}...")
        async with websockets.connect(uri) as websocket:
            print("✅ WebSocket connected!")
            
            # Send start message
            start_msg = {"type": "start", "asr": True, "ser": True}
            await websocket.send(json.dumps(start_msg))
            print("📤 Sent start message")
            
            # Wait for response
            response = await asyncio.wait_for(websocket.recv(), timeout=5.0)
            data = json.loads(response)
            print(f"📥 Received: {data}")
            
            # Send EOS
            eos_msg = {"type": "eos"}
            await websocket.send(json.dumps(eos_msg))
            print("📤 Sent EOS")
            
            # Wait for finalized
            response = await asyncio.wait_for(websocket.recv(), timeout=5.0)
            data = json.loads(response)
            print(f"📥 Received: {data}")
            
            print("✅ WebSocket test completed successfully!")
            
    except Exception as e:
        print(f"❌ WebSocket test failed: {e}")

if __name__ == "__main__":
    asyncio.run(test_minimal_ws())