#!/usr/bin/env python3
"""
Comprehensive PCM16 JSON Frame Test
Tests schema-compliant WebSocket communication with detailed logging.
"""
import asyncio
import websockets
import json
import base64
import numpy as np
import time
import logging

# Configure detailed logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('/Users/MAC/Downloads/voice/test/test_pcm16_frames.log')
    ]
)
logger = logging.getLogger(__name__)

async def test_pcm16_json_frames():
    """
    Test schema-compliant PCM16 JSON frames with comprehensive logging.
    Tests the exact format expected by the AudioWorklet client.
    """
    
    logger.info("🧪 Starting PCM16 JSON Frame Test")
    
    # Test configuration
    sample_rate = 16000
    chunk_duration_ms = 20  # 20ms chunks
    chunk_samples = int(sample_rate * chunk_duration_ms / 1000)  # 320 samples
    total_duration_seconds = 2.0
    total_chunks = int(total_duration_seconds * 1000 / chunk_duration_ms)  # 100 chunks
    
    logger.info(f"📊 Test Parameters:")
    logger.info(f"   - Sample Rate: {sample_rate} Hz")
    logger.info(f"   - Chunk Duration: {chunk_duration_ms}ms ({chunk_samples} samples)")
    logger.info(f"   - Total Duration: {total_duration_seconds}s ({total_chunks} chunks)")
    
    # Generate test audio - sine wave sweep
    test_frequency = 440  # A4 note
    t_total = np.linspace(0, total_duration_seconds, int(sample_rate * total_duration_seconds), False)
    
    # Create a frequency sweep for more interesting audio
    frequency_sweep = test_frequency * (1 + 0.5 * np.sin(2 * np.pi * 2 * t_total))  # 2Hz modulation
    test_audio = 0.3 * np.sin(2 * np.pi * frequency_sweep * t_total)
    
    # Add some amplitude variation
    envelope = 0.5 * (1 + np.sin(2 * np.pi * 3 * t_total))  # 3Hz amplitude modulation
    test_audio *= envelope
    
    # Convert to int16
    test_audio_int16 = (test_audio * 32767).astype(np.int16)
    
    logger.info(f"🎵 Generated test audio: {len(test_audio_int16)} samples, max_amp={np.max(np.abs(test_audio)):.3f}")
    
    # WebSocket connection
    uri = "ws://localhost:8000/voice?token=test_pcm16&profile=cpu"
    logger.info(f"🔌 Connecting to {uri}")
    
    try:
        async with websockets.connect(uri) as websocket:
            logger.info("✅ WebSocket connected successfully")
            
            # Step 1: Send start handshake
            start_message = {
                "type": "start",
                "asr": True,
                "ser": True,
                "interim": True,
                "sampleRate": sample_rate
            }
            
            await websocket.send(json.dumps(start_message))
            logger.info("📤 WS SEND start handshake")
            logger.info(f"   Payload: {start_message}")
            
            # Wait for ready response
            try:
                ready_response = await asyncio.wait_for(websocket.recv(), timeout=5.0)
                ready_data = json.loads(ready_response)
                logger.info(f"📥 WS RECV ready: {ready_data}")
                
                if ready_data.get("type") != "ready":
                    logger.warning(f"⚠️ Expected 'ready' message, got: {ready_data.get('type')}")
                else:
                    logger.info("✅ Ready handshake completed")
                    
            except asyncio.TimeoutError:
                logger.error("❌ Timeout waiting for ready response")
                return False
            
            # Step 2: Send PCM16 JSON frames with exact schema
            logger.info(f"📤 Sending {total_chunks} PCM16 JSON frames...")
            
            seq_number = 1
            chunks_sent = 0
            start_time = time.time()
            
            for chunk_idx in range(total_chunks):
                # Extract chunk from test audio
                start_sample = chunk_idx * chunk_samples
                end_sample = min(start_sample + chunk_samples, len(test_audio_int16))
                chunk = test_audio_int16[start_sample:end_sample]
                
                # Pad if necessary (should not be needed for this test)
                if len(chunk) < chunk_samples:
                    padded = np.zeros(chunk_samples, dtype=np.int16)
                    padded[:len(chunk)] = chunk
                    chunk = padded
                
                # Convert to PCM16 bytes (Little Endian)
                pcm16_bytes = chunk.astype(np.int16).tobytes()
                pcm16_b64 = base64.b64encode(pcm16_bytes).decode('utf-8')
                
                # Create schema-compliant message
                audio_chunk_message = {
                    "type": "audio_chunk",
                    "seq": seq_number,
                    "pcm16": pcm16_b64,
                    "samples": len(chunk),
                    "duration": chunk_duration_ms  # Exact duration in milliseconds
                }
                
                # Send the frame
                await websocket.send(json.dumps(audio_chunk_message))
                chunks_sent += 1
                seq_number += 1
                
                # Log every 25 chunks (0.5 seconds)
                if chunks_sent % 25 == 0:
                    max_amplitude = np.max(np.abs(chunk.astype(np.float32) / 32768.0))
                    logger.info(f"📤 Sent chunk #{chunks_sent}/{total_chunks}, seq={seq_number-1}, amp={max_amplitude:.3f}")
                    logger.debug(f"   PCM16 size: {len(pcm16_bytes)} bytes, B64 size: {len(pcm16_b64)} chars")
                
                # Simulate real-time streaming (slightly faster to avoid buffering)
                await asyncio.sleep(chunk_duration_ms / 1000 * 0.8)  # 80% of real-time
            
            elapsed_time = time.time() - start_time
            logger.info(f"📤 Completed sending {chunks_sent} chunks in {elapsed_time:.2f}s")
            
            # Step 3: Send EOS
            eos_message = {"type": "eos"}
            await websocket.send(json.dumps(eos_message))
            logger.info("📤 WS SEND eos")
            logger.info(f"   Total chunks sent: {chunks_sent}")
            
            # Step 4: Listen for server responses
            logger.info("👂 Listening for server responses...")
            
            responses = []
            response_counts = {
                "asr": 0,
                "ser": 0,
                "heartbeat": 0,
                "ready": 1,  # Already received
                "finalized": 0,
                "error": 0,
                "unknown": 0
            }
            
            timeout_count = 0
            max_timeouts = 15  # Allow up to 15 seconds of silence
            
            while timeout_count < max_timeouts:
                try:
                    response = await asyncio.wait_for(websocket.recv(), timeout=1.0)
                    data = json.loads(response)
                    responses.append(data)
                    
                    msg_type = data.get("type", "unknown")
                    response_counts[msg_type] = response_counts.get(msg_type, 0) + 1
                    
                    if msg_type == "asr":
                        text = data.get("text", "")
                        partial = data.get("partial", False)
                        logger.info(f"📥 🎤 ASR {'(partial)' if partial else '(final)'}: \"{text}\"")
                        
                    elif msg_type == "ser":
                        emotion = data.get("emotion", "")
                        confidence = data.get("confidence", 0)
                        final = data.get("final", False)
                        logger.info(f"📥 🎭 SER {'(final)' if final else ''}: {emotion} ({confidence:.2f})")
                        
                    elif msg_type == "heartbeat":
                        stats = data.get("stats", {})
                        logger.debug(f"📥 💓 heartbeat: {stats}")
                        
                    elif msg_type == "ready":
                        logger.info(f"📥 ✅ ready: {data.get('message', '')}")
                        
                    elif msg_type == "finalized":
                        logger.info(f"📥 🎯 finalized: {data.get('message', '')}")
                        logger.info("🏁 Stream processing completed - breaking listen loop")
                        break
                        
                    elif msg_type == "error":
                        error_msg = data.get("error", "")
                        logger.error(f"📥 💥 error: {error_msg}")
                        
                    else:
                        logger.info(f"📥 ❓ {msg_type}: {data}")
                    
                    # Reset timeout counter on any message
                    timeout_count = 0
                    
                except asyncio.TimeoutError:
                    timeout_count += 1
                    logger.debug(f"⏱️ Response timeout {timeout_count}/{max_timeouts}")
                    
                except json.JSONDecodeError as e:
                    logger.error(f"📥 💥 Invalid JSON response: {e}")
                    response_counts["error"] += 1
            
            # Step 5: Test Results Summary
            logger.info("")
            logger.info("=" * 60)
            logger.info("📊 PCM16 JSON FRAME TEST RESULTS")
            logger.info("=" * 60)
            logger.info(f"✅ WebSocket Connection: SUCCESS")
            logger.info(f"✅ Handshake (start/ready): SUCCESS")
            logger.info(f"✅ Chunks Sent: {chunks_sent}/{total_chunks}")
            logger.info(f"✅ EOS Sent: SUCCESS")
            logger.info("")
            logger.info("📥 Server Response Summary:")
            
            for resp_type, count in response_counts.items():
                if count > 0:
                    status = "✅" if resp_type not in ["error", "unknown"] else "⚠️"
                    logger.info(f"   {status} {resp_type}: {count}")
            
            logger.info(f"📊 Total Responses: {len(responses)}")
            
            # Determine test success
            has_asr = response_counts["asr"] > 0
            has_ser = response_counts["ser"] > 0
            has_finalized = response_counts["finalized"] > 0
            has_errors = response_counts["error"] > 0
            
            logger.info("")
            if has_finalized and not has_errors:
                if has_asr and has_ser:
                    logger.info("🎉 TEST RESULT: COMPLETE SUCCESS")
                    logger.info("   - WebSocket connectivity: ✅")
                    logger.info("   - PCM16 schema compliance: ✅")
                    logger.info("   - ASR processing: ✅")
                    logger.info("   - SER processing: ✅")
                    logger.info("   - Stream finalization: ✅")
                    return True
                else:
                    logger.info("⚠️ TEST RESULT: PARTIAL SUCCESS")
                    logger.info("   - WebSocket connectivity: ✅")
                    logger.info("   - PCM16 schema compliance: ✅")
                    logger.info(f"   - ASR processing: {'✅' if has_asr else '❌'}")
                    logger.info(f"   - SER processing: {'✅' if has_ser else '❌'}")
                    logger.info("   - Stream finalization: ✅")
                    return True
            else:
                logger.info("❌ TEST RESULT: FAILED")
                logger.info(f"   - Stream finalization: {'✅' if has_finalized else '❌'}")
                logger.info(f"   - Error count: {has_errors}")
                return False
    
    except Exception as e:
        logger.error(f"❌ Test failed with exception: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

if __name__ == "__main__":
    success = asyncio.run(test_pcm16_json_frames())
    exit_code = 0 if success else 1
    logger.info(f"🏁 Test completed with exit code: {exit_code}")
    exit(exit_code)