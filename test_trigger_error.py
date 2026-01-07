#!/usr/bin/env python3
"""
Trigger the specific error to see the debugging logs
"""
import asyncio
import websockets
import json
import base64
import numpy as np

async def trigger_error():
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
            
            # Send a few audio chunks to trigger the error
            for i in range(3):
                # Create valid PCM16 data
                audio_data = np.array([1000, -1000] * 240, dtype=np.int16)  # 480 samples
                pcm16_b64 = base64.b64encode(audio_data.tobytes()).decode('ascii')
                
                audio_msg = {
                    "type": "audio_chunk",
                    "seq": i + 1,
                    "pcm16": pcm16_b64,
                    "sampleRate": 16000,
                    "timeMs": 1000 + i * 30
                }
                
                print(f"📤 Sending chunk {i+1}")
                await websocket.send(json.dumps(audio_msg))
                
                # Check for response
                try:
                    response = await asyncio.wait_for(websocket.recv(), timeout=1.0)
                    resp_data = json.loads(response)
                    if resp_data.get('type') == 'error':
                        print(f"❌ Error: {resp_data.get('code')} - {resp_data.get('message')}")
                        break
                    else:
                        print(f"📨 Response: {resp_data.get('type')}")
                except asyncio.TimeoutError:
                    print(f"⏰ No response for chunk {i+1}")
                
                await asyncio.sleep(0.1)
            
            # Send EOS
            await websocket.send(json.dumps({"type": "eos"}))
            
    except Exception as e:
        print(f"❌ Test failed: {e}")

if __name__ == "__main__":
    asyncio.run(trigger_error())