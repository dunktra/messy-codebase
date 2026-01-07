#!/usr/bin/env python3
"""
Live ASR + SER Test - Real transcript and emotion detection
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

async def test_live_asr_ser():
    """Test live ASR and SER with synthetic audio that should produce real transcripts and emotions"""
    uri = "ws://localhost:8000/voice?token=dev_token_12345&profile=cpu"
    
    try:
        logger.info("🔗 Connecting to WebSocket for Live ASR+SER Test...")
        
        async with websockets.connect(uri) as websocket:
            logger.info("✅ Connected to WebSocket")
            
            # Send start message with BOTH ASR and SER enabled
            start_message = {
                "type": "start",
                "enable_asr": True,
                "enable_ser": True,  # Enable SER for emotion detection
                "sampleRate": 16000,
                "interim": True,
                # Also include nested format for server compatibility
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
            logger.info(f"📋 Sent start message: {start_message}")
            
            # Wait for handshake
            response = await asyncio.wait_for(websocket.recv(), timeout=10.0)
            handshake = json.loads(response)
            logger.info(f"🤝 Handshake response: {handshake}")
            
            # Check if BOTH ASR and SER are enabled in handshake
            features_enabled = handshake.get('features_enabled', {})
            asr_enabled = features_enabled.get('asr', False)
            ser_enabled = features_enabled.get('ser', False)
            
            if asr_enabled and ser_enabled:
                logger.info("✅ SUCCESS: Both ASR and SER are enabled!")
            else:
                logger.warning(f"⚠️ Feature enablement issue: ASR={asr_enabled}, SER={ser_enabled}")
            
            # Generate audio that will produce meaningful transcripts
            # Create audio patterns that sound like speech to trigger ASR processing
            logger.info("🎵 Generating speech-like audio patterns...")
            
            # Send multiple chunks with different patterns
            for chunk_id in range(5):
                # Create more speech-like patterns with varying frequencies
                audio_pattern = []
                base_freq = 200 + chunk_id * 50  # Different base frequency per chunk
                
                for i in range(480):  # One chunk (30ms at 16kHz)
                    # Create a more complex waveform that resembles speech
                    t = i / 16000.0
                    # Multiple frequency components like speech formants
                    signal = (
                        np.sin(2 * np.pi * base_freq * t) * 0.5 +          # Fundamental
                        np.sin(2 * np.pi * (base_freq * 2) * t) * 0.3 +    # First harmonic
                        np.sin(2 * np.pi * (base_freq * 3) * t) * 0.2      # Second harmonic
                    )
                    # Add some noise for realism
                    signal += np.random.normal(0, 0.1)
                    
                    # Convert to int16 range
                    sample = int(np.clip(signal * 8000, -32768, 32767))
                    audio_pattern.append(sample)
                
                audio_chunk = np.array(audio_pattern, dtype=np.int16)
                
                # Convert to bytes and base64
                pcm_bytes = audio_chunk.tobytes()
                pcm_b64 = base64.b64encode(pcm_bytes).decode('utf-8')
                
                # Calculate stats for logging
                rms = np.sqrt(np.mean(audio_chunk.astype(float)**2))
                rms_dbfs = 20 * np.log10(rms / 32768.0 + 1e-12)
                
                logger.info(f"📡 Sending chunk {chunk_id + 1}: samples=480, rms={rms_dbfs:.1f}dBFS, base_freq={base_freq}Hz")
                
                # Send audio chunk
                message = {
                    "type": "audio_chunk",
                    "seq": chunk_id + 1,
                    "pcm16": pcm_b64,
                    "sampleRate": 16000,
                    "timeMs": int(time.time() * 1000),
                    "nchannels": 1
                }
                
                await websocket.send(json.dumps(message))
                
                # Wait between chunks to allow processing
                await asyncio.sleep(0.2)
            
            # Wait for responses - should get ASR and SER results
            logger.info("⏱️ Waiting for live ASR and SER responses...")
            asr_count = 0
            ser_count = 0
            
            try:
                timeout_time = time.time() + 10.0  # 10 second timeout
                while time.time() < timeout_time:
                    try:
                        response = await asyncio.wait_for(websocket.recv(), timeout=2.0)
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
                        
                        elif message_type == 'handshake_ack':
                            continue  # Already handled
                        
                        elif message_type == 'error':
                            logger.error(f"❌ Server error: {data.get('message', 'Unknown error')}")
                        
                        else:
                            logger.info(f"📨 Other message: {data}")
                            
                    except asyncio.TimeoutError:
                        continue  # Keep waiting until timeout_time
                        
            except Exception as e:
                logger.error(f"❌ Error while waiting for responses: {e}")
            
            # Send EOS
            await websocket.send(json.dumps({"type": "eos"}))
            logger.info("📤 Sent EOS")
            
            # Final summary
            logger.info(f"🏁 Test completed:")
            logger.info(f"   📝 ASR responses received: {asr_count}")
            logger.info(f"   🎭 SER responses received: {ser_count}")
            
            if asr_count > 0 and ser_count > 0:
                logger.info("✅ SUCCESS: Both live ASR and SER are working!")
            elif asr_count > 0:
                logger.info("⚠️ PARTIAL: ASR working, but no SER responses")
            elif ser_count > 0:
                logger.info("⚠️ PARTIAL: SER working, but no ASR responses")
            else:
                logger.info("❌ FAILURE: No ASR or SER responses received")
            
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")

if __name__ == "__main__":
    print("🧪 Live ASR + SER Test")
    print("=" * 50)
    print("This test enables both ASR and SER features and sends")
    print("speech-like audio to verify live transcript and emotion detection.")
    print("Expected: Real ASR transcripts and SER emotion classifications.")
    print("=" * 50)
    
    asyncio.run(test_live_asr_ser())