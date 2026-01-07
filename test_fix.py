#!/usr/bin/env python3
"""Quick test to verify the authentication fix"""
import asyncio
import websockets
import json

async def test_connection():
    try:
        # Test with correct token
        uri = "ws://localhost:8000/voice?token=dev_token_12345&profile=cpu"
        print(f"Connecting to: {uri}")
        
        async with websockets.connect(uri) as websocket:
            print("✅ Connection successful!")
            
            # Send a simple test message
            test_msg = {"type": "eos"}
            await websocket.send(json.dumps(test_msg))
            print("📤 Sent test EOS message")
            
            # Try to receive a response (with timeout)
            try:
                response = await asyncio.wait_for(websocket.recv(), timeout=10.0)
                print(f"📥 Received: {response}")
            except asyncio.TimeoutError:
                print("⏰ No response received (timeout)")
            
            print("🎉 WebSocket authentication working!")
            return True
            
    except Exception as e:
        print(f"❌ Connection failed: {e}")
        return False

if __name__ == "__main__":
    success = asyncio.run(test_connection())
    exit(0 if success else 1)