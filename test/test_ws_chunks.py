#!/usr/bin/env python3
"""
Simple WebSocket test to verify audio chunk processing is working.
"""
import asyncio
import websockets
import json
import base64
import numpy as np

async def test_audio_chunks():
    """Test sending audio chunks to the WebSocket endpoint."""
    
    # Generate test audio (sine wave at 440Hz for 1 second)
    print("🎵 Generating test audio...")
    sample_rate = 16000
    duration = 1.0  # 1 second
    samples = int(sample_rate * duration)
    t = np.linspace(0, duration, samples, False)
    
    # Generate sine wave
    frequency = 440  # A4 note
    audio_float = 0.3 * np.sin(2 * np.pi * frequency * t)
    
    # Convert to PCM16
    audio_int16 = (audio_float * 32767).astype(np.int16)
    
    print(f"📊 Generated {len(audio_int16)} samples of audio")
    
    # Connect to WebSocket
    uri = "ws://localhost:8000/voice?token=test_token&profile=cpu"
    print(f"🔌 Connecting to {uri}...")
    
    try:
        async with websockets.connect(uri) as websocket:
            print("✅ WebSocket connected")
            
            # Send start handshake
            start_message = {
                "type": "start",
                "format": "pcm16",
                "sampleRate": 16000,
                "channels": 1,
                "features": {
                    "asr": {"enabled": True, "interim": True, "intervalMs": 300},
                    "ser": {"enabled": True, "minVoicedMs": 400, "intervalMs": 500},
                    "tts": {"enabled": False}
                }
            }
            
            await websocket.send(json.dumps(start_message))
            print("📤 Sent start handshake")
            
            # Send audio in 320-sample chunks (20ms @ 16kHz)
            chunk_size = 320
            chunk_count = 0
            
            for i in range(0, len(audio_int16), chunk_size):
                chunk = audio_int16[i:i+chunk_size]
                
                # Pad if needed
                if len(chunk) < chunk_size:
                    padded = np.zeros(chunk_size, dtype=np.int16)
                    padded[:len(chunk)] = chunk
                    chunk = padded
                
                # Encode as base64
                pcm16_bytes = chunk.tobytes()
                pcm16_b64 = base64.b64encode(pcm16_bytes).decode('utf-8')
                
                # Send chunk
                chunk_message = {
                    "type": "chunk",
                    "pcm16": pcm16_b64,
                    "sampleRate": 16000,
                    "timeMs": int(i / sample_rate * 1000)
                }
                
                await websocket.send(json.dumps(chunk_message))
                chunk_count += 1
                print(f"📤 Sent chunk {chunk_count}: {len(chunk)} samples")
                
                # Small delay to simulate real-time
                await asyncio.sleep(0.02)  # 20ms
            
            # Send EOS
            eos_message = {"type": "eos"}
            await websocket.send(json.dumps(eos_message))
            print("📤 Sent EOS")
            
            # Listen for responses
            print("👂 Listening for responses...")
            response_count = 0
            timeout = 10  # 10 seconds
            
            try:
                while response_count < 5 and timeout > 0:  # Listen for up to 5 responses or 10 seconds
                    response = await asyncio.wait_for(websocket.recv(), timeout=1.0)
                    data = json.loads(response)
                    response_count += 1
                    
                    msg_type = data.get("type")
                    print(f"📥 Response {response_count}: {msg_type}")
                    
                    if msg_type == "asr":
                        text = data.get("text", "")
                        partial = data.get("partial", False)
                        print(f"   🎤 ASR: '{text}' (partial: {partial})")
                    elif msg_type == "ser":
                        emotion = data.get("emotion", "")
                        confidence = data.get("confidence", 0)
                        print(f"   🎭 SER: {emotion} (confidence: {confidence:.2f})")
                    elif msg_type == "error":
                        error = data.get("error", "")
                        print(f"   ❌ Error: {error}")
                    
                    timeout -= 1
                    
            except asyncio.TimeoutError:
                print("⏱️ Timeout waiting for responses")
            
            print(f"✅ Test completed - sent {chunk_count} chunks, received {response_count} responses")
            
    except Exception as e:
        print(f"❌ WebSocket test failed: {e}")

if __name__ == "__main__":
    asyncio.run(test_audio_chunks())