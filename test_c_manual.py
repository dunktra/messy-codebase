#!/usr/bin/env python3
"""
Test C Manual - Dummy ASR Echo Mode Test with synthetic audio
"""
import asyncio
import websockets
import json
import base64
import numpy as np
import time
import logging
import os

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

async def test_c_echo_mode():
    """Test C: Dummy ASR echo mode with synthetic audio"""
    uri = "ws://localhost:8000/voice?token=dev_token_12345&profile=cpu"
    
    try:
        logger.info("🔗 Connecting to WebSocket for Test C...")
        
        async with websockets.connect(uri) as websocket:
            logger.info("✅ Connected to WebSocket")
            
            # Send start message with ASR enabled - Use both envelope formats for compatibility
            start_message = {
                "type": "start",
                "enable_asr": True,
                "enable_ser": False,
                "sampleRate": 16000,
                "interim": True,
                # Also include nested format for server compatibility
                "features": {
                    "asr": True,
                    "ser": False,
                    "vad": True
                },
                "config": {
                    "asr_emit_partials": True
                }
            }
            
            await websocket.send(json.dumps(start_message))
            logger.info(f"📋 Sent start message: {start_message}")
            
            # Wait for handshake
            response = await asyncio.wait_for(websocket.recv(), timeout=5.0)
            handshake = json.loads(response)
            logger.info(f"🤝 Handshake response: {handshake}")
            
            # Check if ASR is enabled in handshake
            asr_enabled = handshake.get('features_enabled', {}).get('asr', False)
            if not asr_enabled:
                logger.warning("⚠️ ASR is not enabled in handshake response")
            
            # Generate synthetic audio chunks
            logger.info("🎵 Generating synthetic audio chunks...")
            
            # Send multiple chunks to get echo responses
            for chunk_id in range(3):
                # Create varying audio pattern for each chunk
                audio_pattern = []
                base_value = 500 + chunk_id * 100
                
                for i in range(480):  # One chunk (30ms at 16kHz)
                    if i < 240:
                        audio_pattern.append(base_value + i * 5)
                    else:
                        audio_pattern.append(-(base_value + (i - 240) * 5))
                
                audio_chunk = np.array(audio_pattern, dtype=np.int16)
                
                # Convert to bytes and base64
                pcm_bytes = audio_chunk.tobytes()
                pcm_b64 = base64.b64encode(pcm_bytes).decode('utf-8')
                
                # Calculate expected echo values
                chunk_length = len(audio_chunk)
                avg_amplitude = np.mean(np.abs(audio_chunk))
                rms = np.sqrt(np.mean(audio_chunk**2))
                rms_dbfs = 20 * np.log10(rms + 1e-12)
                
                logger.info(f"📡 Sending chunk {chunk_id + 1}: length={chunk_length}, avgAmp={avg_amplitude:.3f}, rms={rms_dbfs:.1f}dBFS")
                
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
                
                # Wait a bit between chunks
                await asyncio.sleep(0.5)
            
            # Wait for responses
            logger.info("⏱️ Waiting for echo responses...")
            echo_count = 0
            
            try:
                timeout_time = time.time() + 5.0  # 5 second timeout
                while time.time() < timeout_time:
                    try:
                        response = await asyncio.wait_for(websocket.recv(), timeout=1.0)
                        data = json.loads(response)
                        message_type = data.get('type', 'unknown')
                        
                        if message_type in ['asr_result', 'asr_interim']:
                            text = data.get('text', '')
                            echo_count += 1
                            logger.info(f"📡 ECHO RESPONSE #{echo_count}: \"{text}\"")
                            
                            # Verify if it's a proper echo message
                            if '[chunk length=' in text and 'avgAmplitude=' in text:
                                logger.info("✅ Valid echo message received!")
                            else:
                                logger.warning(f"⚠️ Unexpected ASR response: {text}")
                        
                        elif message_type == 'error':
                            logger.error(f"❌ Server error: {data.get('message', 'Unknown error')}")
                        
                        else:
                            logger.info(f"📨 Other response: {data}")
                    
                    except asyncio.TimeoutError:
                        continue  # Keep waiting until timeout_time
                        
            except Exception as e:
                logger.error(f"❌ Error while waiting for responses: {e}")
            
            # Send EOS
            await websocket.send(json.dumps({"type": "eos"}))
            logger.info("📤 Sent EOS")
            
            # Final summary
            if echo_count > 0:
                logger.info(f"✅ Test C completed - Received {echo_count} echo messages")
            else:
                logger.warning("⚠️ Test C completed - No echo messages received (might be normal ASR)")
            
    except Exception as e:
        logger.error(f"❌ Test C failed: {e}")

if __name__ == "__main__":
    print("🧪 Test C - Dummy ASR Echo Mode")
    print("=" * 50)
    print("This test sends synthetic audio and expects echo messages")
    print("in format: [chunk length=N, avgAmplitude=M, rms=XdBFS]")
    print("If TEST_C_ECHO=true is set, you should see echo messages.")
    print("If not set, you'll see normal ASR transcription results.")
    print("=" * 50)
    
    asyncio.run(test_c_echo_mode())