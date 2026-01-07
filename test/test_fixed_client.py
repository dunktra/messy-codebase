#!/usr/bin/env python3
"""
Test script to verify the fixed audio client works correctly.
Checks for proper handshake, audio chunks, and EOS handling.
"""
import asyncio
import websockets
import json
import base64
import numpy as np

async def test_fixed_client():
    """Test the fixed client with exact message format from logs."""
    
    print("🧪 Testing Fixed Audio Client...")
    
    # Generate test audio (sine wave)
    sample_rate = 16000
    duration = 2.0  # 2 seconds of audio
    samples = int(sample_rate * duration)
    t = np.linspace(0, duration, samples, False)
    frequency = 440  # A4 note
    audio_float = 0.5 * np.sin(2 * np.pi * frequency * t)  # Louder signal
    audio_int16 = (audio_float * 32767).astype(np.int16)
    
    print(f"📊 Generated {len(audio_int16)} samples of test audio")
    
    uri = "ws://localhost:8000/voice?token=test_token&profile=cpu"
    print(f"🔌 Connecting to {uri}...")
    
    try:
        async with websockets.connect(uri) as websocket:
            print("✅ WebSocket connected")
            
            # 1. Send start message with exact format from logs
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
            
            # 2. Send audio chunks with exact schema from logs
            chunk_size = 320  # 20ms @ 16kHz
            chunk_count = 0
            seq = 1
            
            for i in range(0, min(len(audio_int16), 8000), chunk_size):  # Send first 0.5 seconds
                chunk = audio_int16[i:i+chunk_size]
                
                # Pad if needed
                if len(chunk) < chunk_size:
                    padded = np.zeros(chunk_size, dtype=np.int16)
                    padded[:len(chunk)] = chunk
                    chunk = padded
                
                # Convert to PCM16 bytes (Little Endian)
                pcm16_bytes = chunk.tobytes()
                
                # Encode as base64
                pcm16_b64 = base64.b64encode(pcm16_bytes).decode('utf-8')
                
                # Send with exact schema from logs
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
                
                max_amp = np.max(np.abs(chunk.astype(np.float32) / 32768.0))
                print(f"📤 WS SEND audio_chunk seq={audio_message['seq']} samples={audio_message['samples']} duration={audio_message['duration']:.1f}ms pcm16_bytes={len(pcm16_bytes)} maxAmp={max_amp:.4f}")
                
                # Small delay to simulate real-time
                await asyncio.sleep(0.02)
            
            # 3. Send EOS
            print("📤 Sending EOS...")
            eos_message = {"type": "eos"}
            await websocket.send(json.dumps(eos_message))
            print(f"📤 WS SEND eos (reason=manual, totalChunks={chunk_count})")
            
            # 4. Listen for all server responses
            print("👂 Listening for server responses...")
            finalized = False
            asr_count = 0
            ser_count = 0
            heartbeat_count = 0
            response_count = 0
            timeout_count = 0
            max_timeout = 15  # Wait longer for processing
            
            # Track last few messages for diagnostics
            last_outbound = [start_message, audio_message, eos_message]
            last_inbound = []
            
            while not finalized and timeout_count < max_timeout:
                try:
                    response = await asyncio.wait_for(websocket.recv(), timeout=1.0)
                    data = json.loads(response)
                    response_count += 1
                    last_inbound.append(data)
                    if len(last_inbound) > 3:
                        last_inbound.pop(0)
                    
                    msg_type = data.get("type")
                    
                    if msg_type == "asr_interim":
                        asr_count += 1
                        text = data.get("text", "")
                        print(f"📥 🎤 interim: \"{text}\"")
                    elif msg_type == "asr_final":
                        asr_count += 1
                        text = data.get("text", "")
                        print(f"📥 🎤 FINAL: \"{text}\"")
                    elif msg_type == "ser":
                        ser_count += 1
                        emotion = data.get("emotion", "")
                        confidence = data.get("confidence", 0)
                        print(f"📥 🎭 emotion: {emotion} ({confidence:.2f})")
                    elif msg_type == "heartbeat":
                        heartbeat_count += 1
                        stats = data.get("stats", {})
                        print(f"📥 💓 heartbeat stats={json.dumps(stats)}")
                        
                        # Check critical stats
                        chunks_in = stats.get("chunksIn", 0)
                        if chunks_in > 0:
                            print(f"✅ Server received {chunks_in} chunks")
                        else:
                            print(f"⚠️ Server chunksIn=0 (check chunk delivery)")
                            
                    elif msg_type == "finalized":
                        print(f"📥 ✅ finalized")
                        print(f"✅ finalized (totalChunks={chunk_count}, lastSeq={seq-1})")
                        finalized = True
                    elif msg_type == "error":
                        error = data.get("error", data.get("message", ""))
                        print(f"📥 💥 error: {error}")
                    else:
                        print(f"📥 ❓ unknown inbound type: {msg_type}")
                    
                except asyncio.TimeoutError:
                    timeout_count += 1
                    print(f"⏱️ Timeout {timeout_count}/{max_timeout}")
            
            # Results summary
            print(f"\n📊 Test Results:")
            print(f"   - Chunks sent: {chunk_count}")
            print(f"   - Responses received: {response_count}")
            print(f"   - ASR messages: {asr_count}")
            print(f"   - SER messages: {ser_count}")
            print(f"   - Heartbeats: {heartbeat_count}")
            print(f"   - Stream finalized: {finalized}")
            
            # Expected results check
            expected_logs = [
                f"📤 WS SEND start",
                f"🚀 first audio_chunk sent",
                f"📈 sentChunkCount=10",
                f"📤 WS SEND eos",
                f"✅ finalized"
            ]
            
            success = all([
                chunk_count > 0,
                asr_count > 0 or ser_count > 0,  # At least some processing
                heartbeat_count > 0,
                finalized
            ])
            
            if success:
                print("✅ ALL EXPECTED BEHAVIORS OBSERVED")
            else:
                print("❌ SOME EXPECTED BEHAVIORS MISSING")
                print("PROTO MISMATCH: show me the inbound/outbound messages")
                print(f"Last 3 outbound: {json.dumps(last_outbound, indent=2)}")
                print(f"Last 3 inbound: {json.dumps(last_inbound, indent=2)}")
            
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test_fixed_client())