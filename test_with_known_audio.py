#!/usr/bin/env python3
"""
Test WebSocket with a known-good audio sample to verify ASR/SER processing.
"""
import asyncio
import base64
import json
import logging
import numpy as np
import websockets
from websockets.exceptions import ConnectionClosed

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def generate_simple_speech_audio(duration_seconds=1.0, sample_rate=16000):
    """Generate simple speech-like audio that should transcribe to something."""
    # Generate a 1-second audio sample with clear speech-like patterns
    t = np.linspace(0, duration_seconds, int(sample_rate * duration_seconds), False)
    
    # Create speech-like formants (vowel sound "ah" at ~220Hz with harmonics)
    f0 = 220  # Fundamental frequency (male voice)
    
    # Speech-like signal with multiple harmonics
    signal = (
        0.5 * np.sin(2 * np.pi * f0 * t) +           # Fundamental
        0.3 * np.sin(2 * np.pi * f0 * 2 * t) +       # 2nd harmonic
        0.2 * np.sin(2 * np.pi * f0 * 3 * t) +       # 3rd harmonic
        0.1 * np.sin(2 * np.pi * f0 * 4 * t)         # 4th harmonic
    )
    
    # Add some formant emphasis (vowel characteristics)
    formant1 = 0.2 * np.sin(2 * np.pi * 730 * t)  # First formant
    formant2 = 0.1 * np.sin(2 * np.pi * 1090 * t) # Second formant
    
    # Combine signals
    speech_audio = signal + formant1 + formant2
    
    # Add gentle amplitude modulation (natural speech rhythm)
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 5 * t)  # 5Hz modulation
    speech_audio *= envelope
    
    # Add small amount of noise
    noise = np.random.normal(0, 0.02, len(speech_audio))
    speech_audio += noise
    
    # Normalize to prevent clipping
    speech_audio = speech_audio * 0.7
    
    # Convert to int16 PCM
    audio_int16 = (speech_audio * 32767).astype(np.int16)
    
    return audio_int16

async def test_with_known_audio():
    """Test WebSocket with known-good audio sample."""
    uri = "ws://127.0.0.1:8000/voice"
    
    try:
        logger.info(f"🎤 Connecting to {uri}...")
        async with websockets.connect(uri) as websocket:
            logger.info("✅ WebSocket connected successfully")
            
            # Send initial message
            await websocket.send(json.dumps({
                "type": "start",
                "asr": True,
                "ser": True, 
                "interim": True,
                "sampleRate": 16000
            }))
            logger.info("📤 Sent start message")
            
            # Wait for models to be ready
            logger.info("⏳ Waiting for models to be ready...")
            await asyncio.sleep(5)
            
            # Generate known-good speech audio
            logger.info("🎵 Generating speech-like audio...")
            audio_data = generate_simple_speech_audio(duration_seconds=2.0)
            chunk_size = 320  # 20ms chunks at 16kHz
            
            # Send audio in chunks
            for i in range(0, len(audio_data), chunk_size):
                chunk = audio_data[i:i+chunk_size]
                if len(chunk) == 0:
                    break
                    
                # Pad the last chunk if necessary
                if len(chunk) < chunk_size:
                    chunk = np.pad(chunk, (0, chunk_size - len(chunk)), 'constant')
                
                chunk_bytes = chunk.tobytes()
                seq = i // chunk_size + 1
                
                message = {
                    "type": "audio_chunk",
                    "seq": seq,
                    "pcm16": base64.b64encode(chunk_bytes).decode('utf-8'),
                    "sampleRate": 16000,
                    "timeMs": seq * 20  # 20ms per chunk
                }
                
                await websocket.send(json.dumps(message))
                logger.info(f"📤 Sent chunk {seq} ({len(chunk_bytes)} bytes)")
                
                # Small delay to simulate real-time
                await asyncio.sleep(0.02)
                
                # Check for any responses
                try:
                    while True:
                        response = await asyncio.wait_for(websocket.recv(), timeout=0.1)
                        logger.info(f"📥 [RESPONSE] {response}")
                        
                        # Parse and show important messages
                        try:
                            data = json.loads(response)
                            msg_type = data.get("type", "unknown")
                            
                            if msg_type == "asr_result":
                                logger.info(f"🎯 ASR RESULT: {data.get('transcript', 'N/A')}")
                            elif msg_type == "ser_result":
                                logger.info(f"😊 SER RESULT: {data.get('emotion', 'N/A')} (confidence: {data.get('confidence', 'N/A')})")
                            elif msg_type == "error":
                                logger.error(f"❌ SERVER ERROR: {data.get('error_type', 'unknown')} - {data.get('message', 'N/A')}")
                                
                        except json.JSONDecodeError:
                            pass
                            
                except asyncio.TimeoutError:
                    pass  # No response yet, continue
            
            # Send EOS to trigger final processing
            await websocket.send(json.dumps({"type": "eos"}))
            logger.info("📤 Sent EOS message")
            
            # Wait for final results
            logger.info("⏳ Waiting for final ASR/SER results...")
            try:
                for _ in range(20):  # Wait for up to 20 responses over 40 seconds
                    response = await asyncio.wait_for(websocket.recv(), timeout=2.0)
                    logger.info(f"📥 [FINAL] {response}")
                    
                    # Parse and show important messages
                    try:
                        data = json.loads(response)
                        msg_type = data.get("type", "unknown")
                        
                        if msg_type == "asr_result":
                            logger.info(f"🎯 FINAL ASR: {data.get('transcript', 'N/A')}")
                        elif msg_type == "ser_result":
                            logger.info(f"😊 FINAL SER: {data.get('emotion', 'N/A')} (confidence: {data.get('confidence', 'N/A')})")
                        elif msg_type == "error":
                            logger.error(f"❌ ERROR: {data.get('error_type', 'unknown')} - {data.get('message', 'N/A')}")
                        elif msg_type == "heartbeat":
                            stats = data.get("stats", {})
                            counters = stats.get("inferenceCounters", {})
                            logger.info(f"💓 HEARTBEAT: ASR({counters.get('asr_success', 0)}/{counters.get('asr_errors', 0)}) "
                                      f"SER({counters.get('ser_success', 0)}/{counters.get('ser_errors', 0)}) "
                                      f"Queue:{stats.get('queueSize', 0)}")
                            
                    except json.JSONDecodeError:
                        pass
                        
            except asyncio.TimeoutError:
                logger.info("No more responses from server")
            
            # Send stop message
            await websocket.send(json.dumps({"type": "stop"}))
            logger.info("📤 Sent stop message")
            
            logger.info("✅ Test completed successfully")
            
    except ConnectionClosed as e:
        logger.error(f"❌ WebSocket connection closed: {e}")
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")

if __name__ == "__main__":
    asyncio.run(test_with_known_audio())