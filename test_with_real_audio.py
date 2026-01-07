#!/usr/bin/env python3
"""
Test the voice streaming system using real audio file for accurate ASR/SER testing.
"""
import asyncio
import base64
import json
import logging
import numpy as np
import websockets
import wave
from websockets.exceptions import ConnectionClosed

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_wav_as_pcm16(wav_path, target_sample_rate=16000):
    """Load WAV file and convert to PCM16 at target sample rate."""
    try:
        # Check if file contains base64 encoded WAV data
        with open(wav_path, 'r') as f:
            content = f.read().strip()
            if content and not content.startswith('RIFF'):
                # Decode base64 WAV data
                import base64
                import io
                wav_data = base64.b64decode(content)
                wav_file = wave.open(io.BytesIO(wav_data), 'rb')
            else:
                wav_file = wave.open(wav_path, 'rb')
        
        with wav_file:
            # Get audio properties
            sample_rate = wav_file.getframerate()
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            frames = wav_file.getnframes()
            
            logger.info(f"📁 Loaded audio: {frames} frames, {sample_rate}Hz, {channels}ch, {sample_width}bytes/sample")
            
            # Read audio data
            audio_data = wav_file.readframes(frames)
            
            # Convert to numpy array based on sample width
            if sample_width == 1:  # 8-bit
                audio_array = np.frombuffer(audio_data, dtype=np.uint8).astype(np.float32)
                audio_array = (audio_array - 128.0) / 128.0  # Convert to signed float32
            elif sample_width == 2:  # 16-bit
                audio_array = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
                audio_array = audio_array / 32768.0
            elif sample_width == 4:  # 32-bit
                audio_array = np.frombuffer(audio_data, dtype=np.int32).astype(np.float32)
                audio_array = audio_array / 2147483648.0
            else:
                raise ValueError(f"Unsupported sample width: {sample_width}")
            
            # Handle multichannel audio (convert to mono)
            if channels > 1:
                audio_array = audio_array.reshape(-1, channels)
                audio_array = np.mean(audio_array, axis=1)  # Mix to mono
            
            # Resample if needed (simple linear interpolation)
            if sample_rate != target_sample_rate:
                logger.info(f"🔄 Resampling from {sample_rate}Hz to {target_sample_rate}Hz")
                resample_ratio = target_sample_rate / sample_rate
                new_length = int(len(audio_array) * resample_ratio)
                if new_length > 0:
                    indices = np.linspace(0, len(audio_array) - 1, new_length)
                    audio_array = np.interp(indices, np.arange(len(audio_array)), audio_array)
            
            # Convert back to PCM16
            audio_pcm16 = (audio_array * 32767).astype(np.int16)
            
            duration_s = len(audio_pcm16) / target_sample_rate
            logger.info(f"✅ Processed audio: {len(audio_pcm16)} samples, {duration_s:.2f}s at {target_sample_rate}Hz")
            
            return audio_pcm16
            
    except Exception as e:
        logger.error(f"❌ Failed to load audio file {wav_path}: {e}")
        return None

async def test_with_real_audio():
    """Test the voice streaming system using real audio."""
    uri = "ws://127.0.0.1:8000/voice"
    
    # Load real audio file
    audio_path = "/Users/MAC/Downloads/voice/test/test_audio.wav"
    audio_data = load_wav_as_pcm16(audio_path)
    
    if audio_data is None:
        logger.error("❌ Failed to load audio file")
        return False, False
    
    try:
        logger.info(f"🎤 Connecting to {uri}...")
        async with websockets.connect(uri) as websocket:
            logger.info("✅ WebSocket connected successfully")
            
            # Message tracking
            asr_results = []
            ser_results = []
            heartbeat_count = 0
            
            # Message listener
            async def message_listener():
                nonlocal heartbeat_count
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
                                heartbeat_count += 1
                                stats = data.get("stats", {})
                                counters = stats.get("inferenceCounters", {})
                                if heartbeat_count % 3 == 0:  # Log every 3rd heartbeat
                                    logger.info(f"💓 HEARTBEAT: ASR({counters.get('asr_success', 0)}/{counters.get('asr_errors', 0)}) SER({counters.get('ser_success', 0)}/{counters.get('ser_errors', 0)})")
                                
                            else:
                                logger.debug(f"❓ Unknown message type: {msg_type}")
                                
                        except json.JSONDecodeError:
                            logger.warning(f"📥 Non-JSON message: {response[:100]}...")
                            
                except Exception as e:
                    logger.error(f"❌ Message listener error: {e}")
                    
                return asr_results, ser_results
            
            # Start message listener
            listener_task = asyncio.create_task(message_listener())
            
            # Send start message with both ASR and SER enabled
            await websocket.send(json.dumps({
                "type": "start",
                "asr": True,
                "ser": True, 
                "interim": True,
                "sampleRate": 16000
            }))
            logger.info("📤 Sent start message (ASR + SER enabled)")
            
            # Send real audio in chunks
            chunk_size = 320  # 20ms chunks at 16kHz
            total_chunks = len(audio_data) // chunk_size + (1 if len(audio_data) % chunk_size else 0)
            
            logger.info(f"📤 Sending real audio: {len(audio_data)} samples in {total_chunks} chunks...")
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
                if seq % 50 == 0:  # Log every 50th chunk (1 second)
                    logger.info(f"📤 Sent chunk {seq}/{total_chunks} ({seq*20}ms)")
                
                # Real-time delay
                await asyncio.sleep(0.02)  # 20ms chunks
            
            # Send EOS to trigger final processing
            await websocket.send(json.dumps({"type": "eos"}))
            logger.info("📤 Sent EOS message")
            
            # Wait for server to finish processing
            logger.info("⏳ Waiting for server to finish processing...")
            await asyncio.sleep(10)  # Give extra time for real audio processing
            
            # Cancel listener and get results
            listener_task.cancel()
            try:
                asr_results, ser_results = await listener_task
            except asyncio.CancelledError:
                asr_results, ser_results = [], []
            
            # Enhanced results summary
            logger.info("=" * 60)
            logger.info("📋 TEST RESULTS SUMMARY")
            logger.info("=" * 60)
            logger.info(f"🎯 ASR Results: {len(asr_results)} transcriptions received")
            if asr_results:
                logger.info(f"   First: '{asr_results[0]}'")
                logger.info(f"   Last:  '{asr_results[-1]}'")
                if len(asr_results) > 2:
                    logger.info(f"   All:   {asr_results}")
            
            logger.info(f"😊 SER Results: {len(ser_results)} emotions detected")
            if ser_results:
                logger.info(f"   Emotions: {ser_results}")
            
            logger.info(f"💓 Heartbeats: {heartbeat_count} received")
            logger.info("=" * 60)
            
            return len(asr_results) > 0, len(ser_results) > 0
            
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        return False, False

if __name__ == "__main__":
    asr_success, ser_success = asyncio.run(test_with_real_audio())
    print(f"\n🎯 ASR Working: {'✅' if asr_success else '❌'}")
    print(f"😊 SER Working: {'✅' if ser_success else '❌'}")
    
    if asr_success and ser_success:
        print("🎉 BOTH ASR AND SER WORKING - System fully operational!")
    elif asr_success:
        print("📝 ASR working but SER needs attention")
    elif ser_success:
        print("😊 SER working but ASR needs attention")
    else:
        print("❌ Both ASR and SER need investigation")