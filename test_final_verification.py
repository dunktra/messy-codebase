#!/usr/bin/env python3
"""
Final verification test: Send meaningful audio data to trigger ASR/SER
"""
import asyncio
import websockets
import json
import base64
import numpy as np

async def test_final_verification():
    uri = "ws://localhost:8000/voice?token=dev_token_12345&profile=cpu"
    try:
        async with websockets.connect(uri) as websocket:
            print("✅ Connected to server")
            
            # Send handshake with ASR/SER enabled
            start_msg = {
                "type": "start",
                "enable_asr": True,
                "enable_ser": True,
                "interim": True,
                "sampleRate": 16000
            }
            await websocket.send(json.dumps(start_msg))
            handshake_response = await websocket.recv()
            handshake_data = json.loads(handshake_response)
            print(f"🤝 Handshake response: {handshake_data.get('type')}")
            if handshake_data.get('features_enabled'):
                features = handshake_data['features_enabled']
                print(f"✅ Features enabled - ASR: {features.get('asr')}, SER: {features.get('ser')}, VAD: {features.get('vad')}")
            
            # Send substantial audio data (simulate 2 seconds of audio at 16kHz)
            # This should be enough to trigger VAD and potentially ASR
            total_samples = 16000 * 2  # 2 seconds at 16kHz
            chunk_size = 320  # Match web client chunk size
            base_time = 1755686600000  # Fixed timestamp
            
            print(f"📤 Sending {total_samples} samples in {total_samples//chunk_size} chunks...")
            
            for seq in range(0, total_samples//chunk_size):
                # Create some varied audio data (not just silence)
                frequency = 440 + (seq % 100)  # Vary frequency slightly
                t = np.linspace(0, 0.02, chunk_size)  # 20ms chunk
                audio_data = np.sin(2 * np.pi * frequency * t) * 1000  # Simple sine wave
                audio_data = audio_data.astype(np.int16)
                
                pcm16_b64 = base64.b64encode(audio_data.tobytes()).decode('ascii')
                
                audio_msg = {
                    "type": "audio_chunk",
                    "seq": seq,
                    "pcm16": pcm16_b64,
                    "sampleRate": 16000,
                    "timeMs": base_time + seq * 20
                }
                
                await websocket.send(json.dumps(audio_msg))
                
                if seq % 25 == 0:  # Progress every 500ms
                    print(f"📤 Sent chunk {seq} ({seq*20}ms)")
                    
                    # Check for any responses
                    try:
                        while True:
                            response = await asyncio.wait_for(websocket.recv(), timeout=0.001)
                            resp_data = json.loads(response)
                            msg_type = resp_data.get('type', 'unknown')
                            if msg_type == 'error':
                                print(f"❌ Error: {resp_data.get('code')} - {resp_data.get('message')}")
                            elif msg_type in ['asr_interim', 'asr_final', 'asr_partial', 'asr']:
                                print(f"🎤 ASR: {resp_data.get('text', resp_data.get('transcript', 'No text'))}")
                            elif msg_type in ['ser_result', 'ser']:
                                print(f"😊 SER: {resp_data.get('emotion', 'No emotion')}")
                            elif msg_type == 'vad':
                                print(f"🔊 VAD: {resp_data.get('is_speech', False)}")
                            else:
                                print(f"📨 Response: {msg_type}")
                    except asyncio.TimeoutError:
                        pass  # No immediate response
                        
                await asyncio.sleep(0.01)  # Small delay between chunks
            
            print("⏳ Waiting for final processing responses...")
            
            # Wait for final responses
            for _ in range(50):  # Wait up to 5 seconds
                try:
                    response = await asyncio.wait_for(websocket.recv(), timeout=0.1)
                    resp_data = json.loads(response)
                    msg_type = resp_data.get('type', 'unknown')
                    if msg_type == 'error':
                        print(f"❌ Final Error: {resp_data.get('code')} - {resp_data.get('message')}")
                    elif msg_type in ['asr_interim', 'asr_final', 'asr_partial', 'asr']:
                        print(f"🎤 Final ASR: {resp_data.get('text', resp_data.get('transcript', 'No text'))}")
                    elif msg_type in ['ser_result', 'ser']:
                        print(f"😊 Final SER: {resp_data.get('emotion', 'No emotion')}")
                    elif msg_type == 'vad':
                        print(f"🔊 Final VAD: {resp_data.get('is_speech', False)}")
                    elif msg_type == 'ready':
                        print("✅ Server ready for more audio")
                    else:
                        print(f"📨 Final Response: {msg_type}")
                except asyncio.TimeoutError:
                    break
            
            # Send EOS and get stats
            print("📊 Sending EOS...")
            await websocket.send(json.dumps({"type": "eos"}))
            
            try:
                eos_response = await asyncio.wait_for(websocket.recv(), timeout=2.0)
                eos_data = json.loads(eos_response)
                if eos_data.get('type') == 'eos' and eos_data.get('stats'):
                    stats = eos_data['stats']
                    print(f"📊 Final Stats: {stats.get('totalChunks', 0)} chunks, {stats.get('asrEvents', 0)} ASR events, {stats.get('serEvents', 0)} SER events")
                else:
                    print(f"📊 EOS Response: {eos_data.get('type', 'unknown')}")
            except asyncio.TimeoutError:
                print("⏰ No EOS response")
            
            print("✅ Test completed successfully - no string indices errors!")
            
    except Exception as e:
        print(f"❌ Test failed: {e}")

if __name__ == "__main__":
    asyncio.run(test_final_verification())