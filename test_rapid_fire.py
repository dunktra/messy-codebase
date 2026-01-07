#!/usr/bin/env python3
"""
Test with rapid-fire audio chunks to simulate web client timing
"""
import asyncio
import websockets
import json
import base64
import numpy as np

async def test_rapid_fire():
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
            
            # Send many audio chunks RAPIDLY (no delay)
            base_time = 1755685337000
            for i in range(50, 70):  # Seq 50-69 like the web client
                audio_data = np.array([1000, -1000] * 160, dtype=np.int16)  # 320 samples
                pcm16_b64 = base64.b64encode(audio_data.tobytes()).decode('ascii')
                
                audio_msg = {
                    "type": "audio_chunk",
                    "seq": i,
                    "pcm16": pcm16_b64,
                    "sampleRate": 16000,
                    "timeMs": base_time + i * 20  # 20ms intervals
                }
                
                print(f"📤 Rapid chunk seq={i}")
                await websocket.send(json.dumps(audio_msg))
                
                # NO DELAY - send as fast as possible
                # Check for any immediate errors
                try:
                    response = await asyncio.wait_for(websocket.recv(), timeout=0.001)  # Very short timeout
                    resp_data = json.loads(response)
                    if resp_data.get('type') == 'error':
                        print(f"❌ Error on seq {i}: {resp_data.get('code')} - {resp_data.get('message')}")
                        break
                    else:
                        print(f"📨 Response to seq {i}: {resp_data.get('type')}")
                except asyncio.TimeoutError:
                    pass  # Continue sending
            
            print("⏳ Waiting for any delayed responses...")
            # Wait for any delayed responses
            for _ in range(10):
                try:
                    response = await asyncio.wait_for(websocket.recv(), timeout=0.5)
                    resp_data = json.loads(response)
                    if resp_data.get('type') == 'error':
                        print(f"❌ Delayed Error: {resp_data.get('code')} - {resp_data.get('message')}")
                    else:
                        print(f"📨 Delayed Response: {resp_data.get('type')}")
                except asyncio.TimeoutError:
                    break
            
            # Send EOS
            await websocket.send(json.dumps({"type": "eos"}))
            
    except Exception as e:
        print(f"❌ Test failed: {e}")

if __name__ == "__main__":
    asyncio.run(test_rapid_fire())