#!/usr/bin/env python3
"""
Quick WebSocket test to verify audio processing is working
"""
import asyncio
import websockets
import json
import base64
import numpy as np
import time

async def test_websocket():
    """Test WebSocket audio processing"""
    uri = "ws://localhost:8000/voice?token=dev_token_12345&profile=cpu"
    
    try:
        async with websockets.connect(uri) as websocket:
            print("🔗 Connected to WebSocket")
            
            # Send start message
            start_msg = {
                "type": "start",
                "asr": True,
                "ser": True,
                "interim": True,
                "sampleRate": 16000
            }
            await websocket.send(json.dumps(start_msg))
            print("📤 Sent start message")
            
            # Create synthetic audio (1 second of 440Hz sine wave)
            sample_rate = 16000
            duration = 1.0  # 1 second
            frequency = 440  # A4 note
            
            t = np.linspace(0, duration, int(sample_rate * duration), False)
            audio_float = np.sin(2 * np.pi * frequency * t) * 0.5  # Moderate volume
            audio_int16 = (audio_float * 32767).astype(np.int16)
            audio_bytes = audio_int16.tobytes()
            
            print(f"🎵 Generated test audio: {len(audio_bytes)} bytes, {len(audio_int16)} samples")
            
            # Send audio chunk
            audio_msg = {
                "type": "audio_chunk",
                "seq": 1,
                "pcm16": base64.b64encode(audio_bytes).decode('ascii')
            }
            await websocket.send(json.dumps(audio_msg))
            print("📤 Sent audio chunk")
            
            # Wait for responses
            for i in range(5):  # Wait up to 5 responses
                try:
                    response = await asyncio.wait_for(websocket.recv(), timeout=3.0)
                    msg = json.loads(response)
                    print(f"📥 Response {i+1}: {msg.get('type')} - {msg}")
                    
                    # Check if we got ASR or SER
                    if msg.get('type') in ['asr_interim', 'asr_final', 'ser']:
                        print(f"✅ SUCCESS: Got {msg.get('type')} response!")
                        return True
                        
                except asyncio.TimeoutError:
                    print(f"⏰ Timeout waiting for response {i+1}")
                    continue
            
            # Send EOS
            eos_msg = {"type": "eos"}
            await websocket.send(json.dumps(eos_msg))
            print("📤 Sent EOS")
            
            # Wait for final responses
            for i in range(3):
                try:
                    response = await asyncio.wait_for(websocket.recv(), timeout=3.0)
                    msg = json.loads(response)
                    print(f"📥 Final response {i+1}: {msg.get('type')} - {msg}")
                except asyncio.TimeoutError:
                    break
                    
    except Exception as e:
        print(f"❌ Error: {e}")
        return False
    
    return False

if __name__ == "__main__":
    success = asyncio.run(test_websocket())
    if success:
        print("🎉 WebSocket audio processing is working!")
    else:
        print("💥 WebSocket audio processing failed!")