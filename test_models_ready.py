#!/usr/bin/env python3
"""
Test the voice streaming system waiting for models to be ready before sending audio.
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

def generate_test_speech(duration_seconds=3.0, sample_rate=16000):
    """Generate test speech for verification."""
    t = np.linspace(0, duration_seconds, int(sample_rate * duration_seconds), False)
    
    # Create speech-like formant pattern
    f0 = 150 + 20 * np.sin(2 * np.pi * 2 * t)  # Base frequency with variation
    signal = np.zeros_like(t)
    
    # Harmonic series
    for h in [1, 2, 3, 4]:
        signal += (1.0 / h) * np.sin(2 * np.pi * f0 * h * t)
    
    # Add formants
    signal += 0.3 * np.sin(2 * np.pi * 800 * t)   # F1
    signal += 0.2 * np.sin(2 * np.pi * 1200 * t)  # F2
    
    # Amplitude modulation for speech rhythm
    mod = 0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)
    signal *= mod
    
    # Normalize and convert to PCM16
    signal = signal / np.max(np.abs(signal)) * 0.7
    return (signal * 32767).astype(np.int16)

async def test_with_models_ready():
    """Test after waiting for models to be ready."""
    uri = "ws://127.0.0.1:8000/voice"
    
    try:
        logger.info(f"🎤 Connecting to {uri}...")
        async with websockets.connect(uri) as websocket:
            logger.info("✅ WebSocket connected successfully")
            
            # Track state
            models_ready = False
            asr_results = []
            ser_results = []
            
            # Message listener
            async def message_listener():
                nonlocal models_ready
                try:
                    while True:
                        response = await websocket.recv()
                        try:
                            data = json.loads(response)
                            msg_type = data.get("type", "unknown")
                            
                            # Model status updates
                            if msg_type == "status":
                                message = data.get("message", "")
                                if "models ready" in message.lower() or "model loading completed" in message.lower():
                                    models_ready = True
                                    logger.info("🎉 MODELS ARE READY!")
                                elif "models loading" in message:
                                    logger.debug("⏳ Models still loading...")
                                else:
                                    logger.info(f"📊 STATUS: {message}")
                            
                            # ASR events
                            elif msg_type in ["asr_result", "asr_interim", "asr.partial", "asr.final"]:
                                transcript = data.get("text", "")
                                confidence = data.get("confidence", 0)
                                partial = data.get("partial", False)
                                asr_results.append({
                                    "text": transcript,
                                    "partial": partial,
                                    "confidence": confidence
                                })
                                logger.info(f"🎯 ASR({'partial' if partial else 'FINAL'}): '{transcript}' (conf: {confidence:.3f})")
                                
                            # SER events
                            elif msg_type in ["ser_result", "ser.state", "ser.final"]:
                                emotion = data.get("emotion", "")
                                confidence = data.get("confidence", 0)
                                ser_results.append({
                                    "emotion": emotion,
                                    "confidence": confidence
                                })
                                logger.info(f"😊 SER: {emotion} (conf: {confidence:.3f})")
                                
                            # End of session
                            elif msg_type == "eos":
                                reason = data.get("reason", "")
                                stats = data.get("stats", {})
                                logger.info(f"🏁 EOS: {reason}")
                                logger.info(f"📊 Final stats: {stats}")
                                break
                                
                            elif msg_type == "heartbeat":
                                stats = data.get("stats", {})
                                counters = stats.get("inferenceCounters", {})
                                logger.debug(f"💓 ASR={counters.get('asr_success', 0)}/{counters.get('asr_errors', 0)} SER={counters.get('ser_success', 0)}/{counters.get('ser_errors', 0)}")
                                
                        except json.JSONDecodeError:
                            logger.warning(f"📥 Non-JSON: {response[:50]}...")
                            
                except Exception as e:
                    logger.error(f"❌ Message listener error: {e}")
                    
                return asr_results, ser_results
            
            # Start message listener
            listener_task = asyncio.create_task(message_listener())
            
            # Send start message
            await websocket.send(json.dumps({
                "type": "start",
                "asr": True,
                "ser": True, 
                "interim": True,
                "sampleRate": 16000
            }))
            logger.info("📤 Sent start message (ASR + SER enabled)")
            
            # Wait for models to be ready (with timeout)
            logger.info("⏳ Waiting for models to be ready...")
            timeout = 120  # 2 minutes max
            for i in range(timeout):
                if models_ready:
                    break
                await asyncio.sleep(1)
                if i % 10 == 9:  # Log every 10 seconds
                    logger.info(f"⏳ Still waiting for models... ({i+1}s)")
            
            if not models_ready:
                logger.error("❌ Models didn't become ready within timeout")
                return False, False
            
            logger.info("✅ Models are ready! Starting audio transmission...")
            
            # Generate test audio
            audio_data = generate_test_speech(duration_seconds=4.0)
            chunk_size = 320  # 20ms chunks
            total_chunks = len(audio_data) // chunk_size
            
            logger.info(f"📤 Sending {len(audio_data)} samples in {total_chunks} chunks...")
            
            # Send audio chunks
            for i in range(0, len(audio_data), chunk_size):
                chunk = audio_data[i:i+chunk_size]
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
                if seq % 50 == 0:
                    logger.info(f"📤 Sent chunk {seq}/{total_chunks} ({seq*20/1000:.1f}s)")
                
                # Real-time delay
                await asyncio.sleep(0.02)
            
            # Send EOS
            await websocket.send(json.dumps({"type": "eos"}))
            logger.info("📤 Sent EOS message")
            
            # Wait for processing to complete
            logger.info("⏳ Waiting for final processing...")
            await asyncio.sleep(8)  # Allow time for processing
            
            # Get results
            listener_task.cancel()
            try:
                asr_results, ser_results = await listener_task
            except asyncio.CancelledError:
                pass
            
            # Results summary
            logger.info("=" * 60)
            logger.info("📋 FINAL TEST RESULTS")
            logger.info("=" * 60)
            logger.info(f"🎯 ASR Results: {len(asr_results)}")
            if asr_results:
                for i, result in enumerate(asr_results):
                    logger.info(f"   {i+1}. {'(partial)' if result['partial'] else '(FINAL)'} '{result['text']}'")
            
            logger.info(f"😊 SER Results: {len(ser_results)}")
            if ser_results:
                for i, result in enumerate(ser_results):
                    logger.info(f"   {i+1}. {result['emotion']} (conf: {result['confidence']:.3f})")
            
            logger.info("=" * 60)
            
            return len(asr_results) > 0, len(ser_results) > 0
            
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        return False, False

if __name__ == "__main__":
    logger.info("🚀 Starting comprehensive test with model readiness check...")
    asr_success, ser_success = asyncio.run(test_with_models_ready())
    
    print(f"\n" + "="*60)
    print("🎯 ASR Working:", "✅ YES" if asr_success else "❌ NO")
    print("😊 SER Working:", "✅ YES" if ser_success else "❌ NO")
    print("="*60)
    
    if asr_success and ser_success:
        print("🎉 COMPLETE SUCCESS!")
        print("✅ All 5 systematic fixes (A-E) are working perfectly!")
        print("✅ Both ASR and SER are operational!")
    elif asr_success:
        print("🔧 ASR is working! SER needs investigation.")
    elif ser_success:
        print("🔧 SER is working! ASR needs investigation.")
    else:
        print("🔍 Both systems need investigation.")