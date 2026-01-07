#!/usr/bin/env python3
"""
Live ASR + SER Test - Longer, more realistic synthetic speech
"""
import asyncio
import websockets
import json
import base64
import numpy as np
import time
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def generate_speech_like_audio(duration_seconds=3.0, sample_rate=16000):
    """Generate longer, more speech-like synthetic audio"""
    total_samples = int(duration_seconds * sample_rate)
    
    # Create more realistic speech-like patterns
    audio = []
    t = np.linspace(0, duration_seconds, total_samples)
    
    # Simulate speech-like formants with envelope
    for i, time_val in enumerate(t):
        # Create envelope (speech has pauses and varying intensity)
        envelope = 0.3 + 0.7 * np.abs(np.sin(2 * np.pi * 0.5 * time_val))  # Slow amplitude modulation
        
        # Multiple frequency components like speech formants
        f1 = 500   # First formant
        f2 = 1500  # Second formant  
        f3 = 2500  # Third formant
        
        # Add some frequency variation over time
        f1_var = f1 + 100 * np.sin(2 * np.pi * 1.2 * time_val)
        f2_var = f2 + 150 * np.sin(2 * np.pi * 0.8 * time_val)
        
        # Mix the components
        signal = (
            0.5 * np.sin(2 * np.pi * f1_var * time_val) +
            0.3 * np.sin(2 * np.pi * f2_var * time_val) +
            0.2 * np.sin(2 * np.pi * f3 * time_val)
        )
        
        # Apply envelope and some noise for realism
        signal = signal * envelope + np.random.normal(0, 0.05)
        
        # Convert to int16 range with some headroom
        sample = int(np.clip(signal * 16000, -32768, 32767))
        audio.append(sample)
    
    return np.array(audio, dtype=np.int16)

async def test_live_longer_audio():
    """Test with longer, more realistic audio"""
    uri = "ws://localhost:8000/voice?token=dev_token_12345&profile=cpu"
    
    try:
        logger.info("🔗 Connecting to WebSocket for Longer Audio Test...")
        
        async with websockets.connect(uri) as websocket:
            logger.info("✅ Connected to WebSocket")
            
            # Send start message with BOTH ASR and SER enabled
            start_message = {
                "type": "start",
                "enable_asr": True,
                "enable_ser": True,
                "sampleRate": 16000,
                "interim": True,
                "features": {
                    "asr": True,
                    "ser": True,
                    "vad": True
                },
                "config": {
                    "asr_emit_partials": True
                }
            }
            
            await websocket.send(json.dumps(start_message))
            logger.info("📋 Sent start message with both ASR and SER enabled")
            
            # Wait for handshake
            response = await asyncio.wait_for(websocket.recv(), timeout=10.0)
            handshake = json.loads(response)
            logger.info(f"🤝 Handshake: ASR={handshake.get('features_enabled', {}).get('asr')}, SER={handshake.get('features_enabled', {}).get('ser')}")
            
            # Generate longer, more realistic audio
            logger.info("🎵 Generating 3 seconds of speech-like audio...")
            audio_data = generate_speech_like_audio(duration_seconds=3.0)
            
            # Send audio in chunks (480 samples = 30ms each at 16kHz)
            chunk_size = 480
            total_chunks = len(audio_data) // chunk_size
            
            logger.info(f"📡 Sending {total_chunks} chunks ({len(audio_data)} samples total)")
            
            for i in range(total_chunks):
                start_idx = i * chunk_size
                end_idx = start_idx + chunk_size
                chunk = audio_data[start_idx:end_idx]
                
                # Convert to bytes and base64
                pcm_bytes = chunk.tobytes()
                pcm_b64 = base64.b64encode(pcm_bytes).decode('utf-8')
                
                # Send chunk
                message = {
                    "type": "audio_chunk",
                    "seq": i + 1,
                    "pcm16": pcm_b64,
                    "sampleRate": 16000,
                    "timeMs": int(time.time() * 1000),
                    "nchannels": 1
                }
                
                await websocket.send(json.dumps(message))
                
                # Send chunks at realistic rate (30ms intervals)
                if i % 10 == 0:  # Log progress every 300ms
                    logger.info(f"📡 Sent chunk {i+1}/{total_chunks} ({(i+1)*30}ms)")
                
                await asyncio.sleep(0.03)  # 30ms interval
            
            logger.info("📡 Finished sending all audio chunks")
            
            # Wait for responses
            logger.info("⏱️ Waiting for ASR and SER responses...")
            asr_count = 0
            ser_count = 0
            
            # Wait for responses with longer timeout for processing
            try:
                timeout_time = time.time() + 15.0  # 15 second timeout
                while time.time() < timeout_time:
                    try:
                        response = await asyncio.wait_for(websocket.recv(), timeout=3.0)
                        data = json.loads(response)
                        message_type = data.get('type', 'unknown')
                        
                        if message_type in ['asr_result', 'asr_interim']:
                            text = data.get('text', '')
                            is_final = not data.get('partial', message_type == 'asr_result')
                            asr_count += 1
                            logger.info(f"🎯 ASR #{asr_count} ({'FINAL' if is_final else 'INTERIM'}): \"{text}\"")
                        
                        elif message_type == 'ser_result':
                            emotion = data.get('emotion', 'unknown')
                            confidence = data.get('confidence', 0.0)
                            ser_count += 1
                            logger.info(f"🎭 SER #{ser_count}: emotion=\"{emotion}\" confidence={confidence:.3f}")
                        
                        elif message_type == 'status':
                            models = data.get('details', {})
                            logger.info(f"📊 Models ready: ASR={models.get('asr')}, SER={models.get('ser')}")
                        
                        elif message_type == 'heartbeat':
                            stats = data.get('stats', {})
                            logger.info(f"💓 Stats: ASR events={stats.get('asrEventsOut', 0)}, SER events={stats.get('serEventsOut', 0)}")
                            
                    except asyncio.TimeoutError:
                        continue
                        
            except Exception as e:
                logger.error(f"❌ Error waiting for responses: {e}")
            
            # Send EOS and wait briefly for final results
            await websocket.send(json.dumps({"type": "eos"}))
            logger.info("📤 Sent EOS, waiting for final results...")
            
            # Wait a bit more for final processing
            try:
                for _ in range(3):
                    response = await asyncio.wait_for(websocket.recv(), timeout=5.0)
                    data = json.loads(response)
                    message_type = data.get('type', 'unknown')
                    
                    if message_type in ['asr_result', 'asr_interim']:
                        text = data.get('text', '')
                        asr_count += 1
                        logger.info(f"🎯 FINAL ASR #{asr_count}: \"{text}\"")
                    elif message_type == 'ser_result':
                        emotion = data.get('emotion', 'unknown')
                        confidence = data.get('confidence', 0.0)
                        ser_count += 1
                        logger.info(f"🎭 FINAL SER #{ser_count}: emotion=\"{emotion}\" confidence={confidence:.3f}")
                        
            except asyncio.TimeoutError:
                logger.info("⏰ Final timeout reached")
            
            # Summary
            logger.info(f"🏁 Test Summary:")
            logger.info(f"   📝 ASR responses: {asr_count}")
            logger.info(f"   🎭 SER responses: {ser_count}")
            
            if asr_count > 0 and ser_count > 0:
                logger.info("🎉 SUCCESS: Both ASR and SER working with longer audio!")
            elif asr_count > 0:
                logger.info("⚠️ PARTIAL SUCCESS: ASR working, SER needs attention")
            elif ser_count > 0:
                logger.info("⚠️ PARTIAL SUCCESS: SER working, ASR needs attention") 
            else:
                logger.info("❌ No responses received - check server logs")
            
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")

if __name__ == "__main__":
    print("🧪 Live ASR + SER Test - Longer Audio")
    print("=" * 50)
    print("This test sends 3 seconds of realistic speech-like audio")
    print("to verify both ASR transcription and SER emotion detection.")
    print("=" * 50)
    
    asyncio.run(test_live_longer_audio())