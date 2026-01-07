#!/usr/bin/env python3
"""
Test with exact same audio chunk size as web client (320 samples = 640 bytes)
"""
import asyncio
import websockets
import json
import base64
import numpy as np

async def test_exact_size():
    uri = "ws://localhost:8000/voice?token=dev_token_12345&profile=cpu"
    try:
        async with websockets.connect(uri) as websocket:
            print("✅ Connected")
            
            # Send handshake
            start_msg = {
                "type": "start",
                "enable_asr": True,
                "enable_ser": True,
                "interim": True,
                "sampleRate": 16000
            }
            await websocket.send(json.dumps(start_msg))
            handshake_response = await websocket.recv()
            print(f"🤝 Handshake: {json.loads(handshake_response)['type']}")
            
            # Send audio chunk with EXACT same size as web client (320 samples = 640 bytes)
            audio_data = np.array([1000, -1000] * 160, dtype=np.int16)  # 320 samples (not 480)
            print(f"🎵 Generated {len(audio_data)} samples, {len(audio_data.tobytes())} bytes")
            pcm16_b64 = base64.b64encode(audio_data.tobytes()).decode('ascii')
            print(f"📦 Base64 length: {len(pcm16_b64)} chars")
            
            audio_msg = {
                "type": "audio_chunk",
                "seq": 57,  # Same sequence number as in the error
                "pcm16": pcm16_b64,
                "sampleRate": 16000,
                "timeMs": 1755685337123  # Same timestamp as in error
            }
            
            print(f"📤 Sending chunk seq=57 with {len(audio_data)} samples")
            print(f"📤 Message size: {len(json.dumps(audio_msg))} chars")
            await websocket.send(json.dumps(audio_msg))
            
            # Check for response
            try:
                response = await asyncio.wait_for(websocket.recv(), timeout=2.0)
                resp_data = json.loads(response)
                if resp_data.get('type') == 'error':
                    print(f"❌ Error: {resp_data.get('code')} - {resp_data.get('message')}")
                else:
                    print(f"📨 Response: {resp_data.get('type')}")
            except asyncio.TimeoutError:
                print(f"⏰ No response")
            
            # Send EOS
            await websocket.send(json.dumps({"type": "eos"}))
            
    except Exception as e:
        print(f"❌ Test failed: {e}")

if __name__ == "__main__":
    asyncio.run(test_exact_size())