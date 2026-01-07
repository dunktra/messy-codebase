#!/usr/bin/env python3
"""
Test the fixed session handling with proper stop signals and queue drainage monitoring.
"""
import asyncio
import base64
import json
import logging
import numpy as np
import websockets
from websockets.exceptions import ConnectionClosed
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def generate_realistic_speech(duration_seconds=2.0, sample_rate=16000):
    """Generate realistic speech audio."""
    t = np.linspace(0, duration_seconds, int(sample_rate * duration_seconds), False)
    
    # Multi-formant speech synthesis
    f0 = 150 + 30 * np.sin(2 * np.pi * 2 * t)  # Varying pitch
    
    # Harmonic series
    signal = np.zeros_like(t)
    for harmonic in [1, 2, 3, 4]:
        amp = 1.0 / harmonic
        signal += amp * np.sin(2 * np.pi * f0 * harmonic * t)
    
    # Formants for vowel sounds
    formant1 = 0.4 * np.sin(2 * np.pi * 800 * t)
    formant2 = 0.3 * np.sin(2 * np.pi * 1200 * t)
    signal += formant1 + formant2
    
    # Natural amplitude envelope
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)
    signal *= envelope
    
    # Normalize and convert to PCM16
    signal = signal * 0.7
    return (signal * 32767).astype(np.int16)

async def test_session_handling():
    """Test proper session handling with explicit stop signal."""
    uri = "ws://127.0.0.1:8000/voice"
    
    try:
        logger.info(f"🎤 Connecting to {uri}...")
        async with websockets.connect(uri) as websocket:
            logger.info("✅ WebSocket connected successfully")
            
            # Message tracking
            asr_messages = []
            heartbeat_messages = []
            stop_confirmed = False
            
            # Message listener with detailed tracking
            async def message_listener():
                nonlocal stop_confirmed
                try:
                    while True:
                        response = await websocket.recv()
                        try:
                            data = json.loads(response)
                            msg_type = data.get("type", "unknown")
                            
                            if msg_type in ["asr_result", "asr_interim", "asr"]:
                                transcript = data.get("text", "")
                                asr_messages.append({
                                    "text": transcript,
                                    "timestamp": data.get("ts", 0),
                                    "partial": data.get("partial", False)
                                })
                                logger.info(f"🎯 ASR: '{transcript}' at {data.get('ts', 0)}")
                                
                            elif msg_type == "heartbeat":
                                stats = data.get("stats", {})
                                heartbeat_messages.append(stats)
                                counters = stats.get("inferenceCounters", {})
                                logger.info(f"💓 HEARTBEAT: chunks={stats.get('chunksIn', 0)} "
                                          f"queue={stats.get('queueSize', 0)} "
                                          f"ASR={counters.get('asr_success', 0)}/{counters.get('asr_errors', 0)}")
                                
                            elif msg_type == "stop_confirmed":
                                stop_confirmed = True
                                logger.info(f"🛑 STOP CONFIRMED: {data.get('message', '')}")
                                logger.info(f"📊 Final stats: {data.get('stats', {})}")
                                break
                                
                            elif msg_type == "eos":
                                logger.info(f"📋 EOS: {data.get('reason', '')} - {data.get('stats', {})}")
                                
                            elif msg_type == "status":
                                logger.info(f"📊 STATUS: {data.get('message', '')}")
                                
                        except json.JSONDecodeError:
                            logger.warning(f"📥 Non-JSON: {response[:50]}...")
                            
                except ConnectionClosed:
                    logger.info("📥 Connection closed")
                except Exception as e:
                    logger.error(f"❌ Listener error: {e}")
            
            # Start listener
            listener_task = asyncio.create_task(message_listener())
            
            # Send handshake
            await websocket.send(json.dumps({
                "type": "start",
                "asr": True,
                "ser": True,
                "interim": True,
                "sampleRate": 16000
            }))
            logger.info("📤 Sent handshake")
            
            # Wait for setup
            await asyncio.sleep(2)
            
            # Generate and send audio
            logger.info("🎵 Generating speech audio...")
            audio_data = generate_realistic_speech(duration_seconds=3.0)
            chunk_size = 320
            total_chunks = len(audio_data) // chunk_size
            
            logger.info(f"📤 Sending {total_chunks} audio chunks...")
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
                
                # Log progress
                if seq % 25 == 0:
                    logger.info(f"📤 Sent chunk {seq}/{total_chunks}")
                
                # Real-time delay
                await asyncio.sleep(0.02)
            
            logger.info(f"📤 Finished sending {total_chunks} chunks")
            
            # Wait briefly to see any processing
            await asyncio.sleep(1)
            
            # 🛑 SEND EXPLICIT STOP SIGNAL
            logger.info("🛑 Sending explicit STOP signal...")
            await websocket.send(json.dumps({"type": "stop"}))
            
            # Wait for stop confirmation
            stop_timeout = 5.0
            start_time = time.time()
            while not stop_confirmed and (time.time() - start_time) < stop_timeout:
                await asyncio.sleep(0.1)
            
            if stop_confirmed:
                logger.info("✅ Stop confirmation received")
            else:
                logger.warning("⚠️ Stop confirmation timeout")
            
            # Wait a bit more to see if any ghost messages appear
            logger.info("👻 Waiting to detect any ghost transcriptions...")
            asr_count_before = len(asr_messages)
            await asyncio.sleep(3)
            asr_count_after = len(asr_messages)
            
            if asr_count_after > asr_count_before:
                logger.error(f"👻 GHOST MESSAGES DETECTED: {asr_count_after - asr_count_before} after stop!")
                for msg in asr_messages[asr_count_before:]:
                    logger.error(f"   Ghost: '{msg['text']}' at {msg['timestamp']}")
            else:
                logger.info("✅ No ghost messages detected - clean stop!")
            
            # Cancel listener
            listener_task.cancel()
            try:
                await listener_task
            except asyncio.CancelledError:
                pass
            
            # Summary
            logger.info("📋 TEST SUMMARY:")
            logger.info(f"   Total ASR messages: {len(asr_messages)}")
            logger.info(f"   Total heartbeats: {len(heartbeat_messages)}")
            logger.info(f"   Stop confirmed: {stop_confirmed}")
            logger.info(f"   Ghost messages: {max(0, asr_count_after - asr_count_before)}")
            
            if heartbeat_messages:
                final_stats = heartbeat_messages[-1]
                logger.info(f"   Final queue size: {final_stats.get('queueSize', 'unknown')}")
                logger.info(f"   Final chunks processed: {final_stats.get('chunksIn', 'unknown')}")
            
            return len(asr_messages) > 0, stop_confirmed, asr_count_after == asr_count_before
            
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        return False, False, False

if __name__ == "__main__":
    asr_working, stop_working, no_ghosts = asyncio.run(test_session_handling())
    
    print(f"\n📋 RESULTS:")
    print(f"🎯 ASR Working: {'✅' if asr_working else '❌'}")
    print(f"🛑 Stop Signal Working: {'✅' if stop_working else '❌'}")
    print(f"👻 No Ghost Messages: {'✅' if no_ghosts else '❌'}")
    
    if asr_working and stop_working and no_ghosts:
        print("🎉 ALL TESTS PASSED - Session handling fixed!")
    else:
        print("❌ Some tests failed - check logs for details")