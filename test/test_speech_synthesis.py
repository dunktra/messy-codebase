#!/usr/bin/env python3
"""
Test script with synthesized speech-like audio to verify ASR functionality.
"""
import asyncio
import websockets
import json
import base64
import numpy as np

async def test_speech_asr():
    """Test with synthesized speech-like patterns"""
    
    print("🧪 Testing Enhanced Voice Server with Speech-like Audio...")
    
    # Generate speech-like audio with formant patterns
    sample_rate = 16000
    duration = 3.0  # 3 seconds of audio
    samples = int(sample_rate * duration)
    t = np.linspace(0, duration, samples, False)
    
    # Create speech-like signal with multiple formants
    # Simulate vowel /a/ sound with formants at ~700Hz, 1220Hz, 2600Hz
    formant1 = 0.3 * np.sin(2 * np.pi * 700 * t)
    formant2 = 0.2 * np.sin(2 * np.pi * 1220 * t) 
    formant3 = 0.1 * np.sin(2 * np.pi * 2600 * t)
    
    # Add some pitch variation (fundamental frequency around 150Hz)
    pitch_mod = 150 + 20 * np.sin(2 * np.pi * 3 * t)  # Varying F0
    fundamental = 0.4 * np.sin(2 * np.pi * pitch_mod * t)
    
    # Combine signals
    speech_like = fundamental + formant1 + formant2 + formant3
    
    # Add some noise for realism
    noise = 0.05 * np.random.normal(0, 1, len(speech_like))
    speech_like += noise
    
    # Apply envelope (speech-like amplitude modulation)
    envelope = 0.5 * (1 + np.sin(2 * np.pi * 5 * t))  # 5Hz modulation
    speech_like *= envelope
    
    # Normalize
    speech_like = 0.6 * speech_like / np.max(np.abs(speech_like))
    audio_int16 = (speech_like * 32767).astype(np.int16)
    
    print(f"📊 Generated {len(audio_int16)} samples of speech-like audio")
    
    uri = "ws://localhost:8000/voice?token=test_token&profile=cpu"
    print(f"🔌 Connecting to {uri}...")
    
    try:
        async with websockets.connect(uri) as websocket:
            print("✅ WebSocket connected")
            
            # Send start message
            start_message = {
                "type": "start",
                "asr": True,
                "ser": True,
                "interim": True,
                "sampleRate": 16000
            }
            
            await websocket.send(json.dumps(start_message))
            print("📤 WS SEND start")
            
            # Wait for ready response
            ready_response = await websocket.recv()
            ready_data = json.loads(ready_response)
            print(f"📥 Received: {ready_data}")
            
            # Send audio chunks
            chunk_size = 320  # 20ms @ 16kHz
            chunk_count = 0
            seq = 1
            
            print("📤 Sending speech-like audio chunks...")
            for i in range(0, min(len(audio_int16), 24000), chunk_size):  # First 1.5 seconds
                chunk = audio_int16[i:i+chunk_size]
                
                # Pad if needed
                if len(chunk) < chunk_size:
                    padded = np.zeros(chunk_size, dtype=np.int16)
                    padded[:len(chunk)] = chunk
                    chunk = padded
                
                # Convert to PCM16 bytes (Little Endian)
                pcm16_bytes = chunk.tobytes()
                pcm16_b64 = base64.b64encode(pcm16_bytes).decode('utf-8')
                
                # Send with schema
                audio_message = {
                    "type": "audio_chunk",
                    "seq": seq,
                    "pcm16": pcm16_b64,
                    "samples": len(chunk),
                    "duration": (len(chunk) / sample_rate) * 1000
                }
                
                await websocket.send(json.dumps(audio_message))
                chunk_count += 1
                seq += 1
                
                if chunk_count % 25 == 0:  # Log every 0.5 seconds
                    max_amp = np.max(np.abs(chunk.astype(np.float32) / 32768.0))
                    print(f"📤 Sent chunk #{chunk_count}, maxAmp={max_amp:.3f}")
                
                # Small delay to simulate real-time with some buffering
                await asyncio.sleep(0.015)  # Slightly faster than real-time
            
            # Send EOS
            print("📤 Sending EOS...")
            eos_message = {"type": "eos"}
            await websocket.send(json.dumps(eos_message))
            print(f"📤 WS SEND eos (reason=manual, totalChunks={chunk_count})")
            
            # Listen for responses
            print("👂 Listening for server responses...")
            responses = []
            asr_count = 0
            ser_count = 0
            heartbeat_count = 0
            timeout_count = 0
            max_timeout = 10
            
            while timeout_count < max_timeout:
                try:
                    response = await asyncio.wait_for(websocket.recv(), timeout=1.0)
                    data = json.loads(response)
                    responses.append(data)
                    
                    msg_type = data.get("type")
                    
                    if msg_type == "asr":
                        asr_count += 1
                        text = data.get("text", "")
                        partial = data.get("partial", False)
                        print(f"📥 🎤 ASR {'(partial)' if partial else '(final)'}: \"{text}\"")
                    elif msg_type == "ser":
                        ser_count += 1
                        emotion = data.get("emotion", "")
                        confidence = data.get("confidence", 0)
                        final = data.get("final", False)
                        print(f"📥 🎭 SER {'(final)' if final else ''}: {emotion} ({confidence:.2f})")
                    elif msg_type == "heartbeat":
                        heartbeat_count += 1
                        stats = data.get("stats", {})
                        print(f"📥 💓 heartbeat: {stats}")
                    elif msg_type == "finalized":
                        print(f"📥 ✅ finalized")
                        break
                    elif msg_type == "error":
                        error = data.get("error", "")
                        print(f"📥 💥 error: {error}")
                    else:
                        print(f"📥 ❓ {msg_type}: {data}")
                        
                except asyncio.TimeoutError:
                    timeout_count += 1
                    print(f"⏱️ Timeout {timeout_count}/{max_timeout}")
            
            # Results summary
            print(f"\\n📊 Test Results:")
            print(f"   - Chunks sent: {chunk_count}")
            print(f"   - Total responses: {len(responses)}")
            print(f"   - ASR messages: {asr_count}")
            print(f"   - SER messages: {ser_count}")
            print(f"   - Heartbeats: {heartbeat_count}")
            
            if asr_count > 0 and ser_count > 0:
                print("✅ SUCCESS: Both ASR and SER produced outputs!")
            elif ser_count > 0:
                print("⚠️ PARTIAL: SER working, but ASR didn't recognize speech patterns")
                print("   (This is expected with synthesized audio - try real speech)")
            else:
                print("❌ FAILED: No ASR or SER outputs")
                
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test_speech_asr())