#!/usr/bin/env python3
"""
Test script to verify the fixed voice streaming system with proper ASR/SER output.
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

def generate_speech_pcm16(duration_seconds=2.0, sample_rate=16000):
    """Generate realistic speech-like audio in PCM16 format."""
    # Generate a more speech-like signal with formants
    t = np.linspace(0, duration_seconds, int(sample_rate * duration_seconds), False)
    
    # Fundamental frequency with natural variation
    f0_base = 150  # Base frequency
    f0_variation = 20 * np.sin(2 * np.pi * 3 * t)  # 3Hz variation
    f0 = f0_base + f0_variation
    
    # Create harmonic series (typical of human speech)
    signal = np.zeros_like(t)
    for harmonic in [1, 2, 3, 4]:
        amplitude = 1.0 / harmonic  # Natural harmonic decay
        signal += amplitude * np.sin(2 * np.pi * f0 * harmonic * t)
    
    # Add formants (vowel-like resonances)
    formant1 = 0.3 * np.sin(2 * np.pi * 800 * t)   # First formant
    formant2 = 0.2 * np.sin(2 * np.pi * 1200 * t)  # Second formant
    signal += formant1 + formant2
    
    # Add amplitude envelope (natural speech rhythm)
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)  # 4Hz modulation
    signal *= envelope
    
    # Normalize and convert to PCM16
    signal = signal * 0.6  # Prevent clipping
    signal_int16 = (signal * 32767).astype(np.int16)
    
    return signal_int16

async def test_fixed_system():
    """Test the fixed voice streaming system."""
    uri = "ws://127.0.0.1:8000/voice"
    
    try:
        logger.info(f"🎤 Connecting to {uri}...")
        async with websockets.connect(uri) as websocket:
            logger.info("✅ WebSocket connected successfully")
            
            # Send start message
            await websocket.send(json.dumps({
                "type": "start",
                "asr": True,
                "ser": True, 
                "interim": True,
                "sampleRate": 16000
            }))
            logger.info("📤 Sent start message")
            
            # Start message listener for real-time results
            async def message_listener():
                """Background listener for ASR/SER results."""
                asr_results = []
                ser_results = []
                
                try:
                    while True:
                        response = await websocket.recv()
                        try:
                            data = json.loads(response)
                            msg_type = data.get("type", "unknown")
                            
                            # ASR events (interim and final)
                            if msg_type in ["asr_result", "asr_interim", "asr.partial", "asr.final"]:
                                transcript = data.get("text", "")
                                confidence = data.get("confidence", 0)
                                partial = data.get("partial", False)
                                asr_results.append(transcript)
                                logger.info(f"🎯 ASR({'partial' if partial else 'final'}): '{transcript}' (conf: {confidence:.3f})")
                                
                            # SER events (emotion)
                            elif msg_type in ["ser_result", "ser.state", "ser.final"]:
                                emotion = data.get("emotion", "")
                                confidence = data.get("confidence", 0)
                                ser_results.append(emotion)
                                logger.info(f"😊 SER: {emotion} (conf: {confidence:.3f})")
                                
                            # Server control messages
                            elif msg_type == "eos":
                                reason = data.get("reason", "")
                                stats = data.get("stats", {})
                                logger.info(f"🏁 EOS: {reason} - Final stats: {stats}")
                                break  # End session
                                
                            elif msg_type == "status":
                                logger.info(f"📊 STATUS: {data.get('message', '')}")
                                
                            elif msg_type == "heartbeat":
                                stats = data.get("stats", {})
                                counters = stats.get("inferenceCounters", {})
                                logger.info(f"💓 HEARTBEAT: ASR({counters.get('asr_success', 0)}/{counters.get('asr_errors', 0)}) SER({counters.get('ser_success', 0)}/{counters.get('ser_errors', 0)})")
                                
                            else:
                                logger.warning(f"❓ Unknown message type: {msg_type} - {data}")
                        except json.JSONDecodeError:
                            logger.warning(f"📥 Non-JSON message: {response[:100]}...")
                            
                except Exception as e:
                    logger.error(f"❌ Message listener error: {e}")
                    
                return asr_results, ser_results
            
            # Start message listener
            listener_task = asyncio.create_task(message_listener())
            
            # Generate realistic speech audio
            logger.info("🎵 Generating speech-like audio...")
            audio_data = generate_speech_pcm16(duration_seconds=3.0)
            chunk_size = 320  # 20ms chunks at 16kHz
            
            # Send audio chunks
            logger.info(f"📤 Sending {len(audio_data)} samples in {len(audio_data)//chunk_size} chunks...")
            for i in range(0, len(audio_data), chunk_size):
                chunk = audio_data[i:i+chunk_size]
                if len(chunk) == 0:
                    break
                    
                # Pad last chunk if necessary
                if len(chunk) < chunk_size:
                    chunk = np.pad(chunk, (0, chunk_size - len(chunk)), 'constant')
                
                chunk_bytes = chunk.tobytes()
                seq = i // chunk_size + 1
                
                message = {
                    "type": "audio_chunk",
                    "seq": seq,
                    "pcm16": base64.b64encode(chunk_bytes).decode('utf-8'),
                    "sampleRate": 16000,
                    "timeMs": seq * 20
                }
                
                await websocket.send(json.dumps(message))
                if seq % 10 == 0:  # Log every 10th chunk
                    logger.info(f"📤 Sent chunk {seq}")
                
                # Real-time delay
                await asyncio.sleep(0.02)  # 20ms chunks
            
            # Send EOS to trigger final processing
            await websocket.send(json.dumps({"type": "eos"}))
            logger.info("📤 Sent EOS message")
            
            # Wait for server EOS confirmation (finishing state)
            logger.info("⏳ Waiting for server to finish processing...")
            await asyncio.sleep(8)  # Give more time for processing
            
            # Cancel listener and get results
            listener_task.cancel()
            try:
                asr_results, ser_results = await listener_task
            except asyncio.CancelledError:
                asr_results, ser_results = [], []
            
            # Summary with better UX feedback
            logger.info(f"✅ Test completed - ASR results: {len(asr_results)}, SER results: {len(ser_results)}")
            
            if len(asr_results) == 0:
                logger.warning("⚠️ No speech detected - check audio input or microphone")
            else:
                logger.info(f"🎯 Final transcript: '{asr_results[-1] if asr_results else 'None'}'")
                if len(asr_results) > 1:
                    logger.info(f"🎯 All transcripts: {asr_results}")
            
            if len(ser_results) == 0:
                logger.warning("⚠️ No emotions detected - check audio processing")
            else:
                logger.info(f"😊 Final emotion: {ser_results[-1] if ser_results else 'None'}")
                if len(ser_results) > 1:
                    logger.info(f"😊 All emotions: {ser_results}")
            
            return len(asr_results) > 0, len(ser_results) > 0
            
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        return False, False

if __name__ == "__main__":
    asr_success, ser_success = asyncio.run(test_fixed_system())
    print(f"\n🎯 ASR Working: {'✅' if asr_success else '❌'}")
    print(f"😊 SER Working: {'✅' if ser_success else '❌'}")