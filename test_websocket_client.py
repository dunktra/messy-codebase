#!/usr/bin/env python3
"""
Simple WebSocket test client to trigger consumer task creation and test audio processing.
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

async def test_websocket_connection():
    """Test WebSocket connection and send test audio data."""
    uri = "ws://127.0.0.1:8000/voice"
    
    try:
        logger.info(f"Connecting to {uri}...")
        async with websockets.connect(uri) as websocket:
            logger.info("✅ WebSocket connected successfully")
            
            # Send initial message with correct format
            await websocket.send(json.dumps({
                "type": "start",
                "asr": True,
                "ser": True, 
                "interim": True,
                "sampleRate": 16000
            }))
            logger.info("📤 Sent start message")
            
            # 🔍 ENHANCED MESSAGE HANDLING - Listen for initial responses with raw logging
            try:
                response = await asyncio.wait_for(websocket.recv(), timeout=2.0)
                logger.info(f"📥 [RAW_MSG] {response}")
                
                # Parse and categorize the message
                try:
                    data = json.loads(response)
                    msg_type = data.get("type", "unknown")
                    logger.info(f"📥 [PARSED] type={msg_type} keys={list(data.keys())}")
                    
                    if msg_type == "status":
                        logger.info(f"📊 [STATUS] {data.get('message', 'N/A')} details={data.get('details', {})}")
                    elif msg_type == "error":
                        logger.error(f"❌ [ERROR] {data.get('error_type', 'unknown')}: {data.get('message', 'N/A')}")
                        
                except json.JSONDecodeError:
                    logger.warning("📥 [RAW_ONLY] Non-JSON message received")
                    
            except asyncio.TimeoutError:
                logger.info("No immediate response from server")
            
            # 🔍 ENHANCED CLIENT - Start background message listener
            async def message_listener():
                """Background task to listen for all server messages with enhanced logging."""
                try:
                    while True:
                        response = await websocket.recv()
                        logger.info(f"📥 [RAW_MSG] {response}")
                        
                        # Parse and categorize messages
                        try:
                            data = json.loads(response)
                            msg_type = data.get("type", "unknown")
                            
                            if msg_type == "asr_result":
                                logger.info(f"🎯 [ASR] '{data.get('transcript', 'N/A')}' conf={data.get('confidence', 'N/A')}")
                            elif msg_type == "ser_result":
                                logger.info(f"😊 [SER] {data.get('emotion', 'N/A')} conf={data.get('confidence', 'N/A')}")
                            elif msg_type == "heartbeat":
                                stats = data.get("stats", {})
                                counters = stats.get("inferenceCounters", {})
                                logger.info(f"💓 [HEARTBEAT] ASR({counters.get('asr_success', 0)}/{counters.get('asr_errors', 0)}) "
                                          f"SER({counters.get('ser_success', 0)}/{counters.get('ser_errors', 0)}) "
                                          f"Queue:{stats.get('queueSize', 0)}")
                            elif msg_type == "status":
                                logger.info(f"📊 [STATUS] {data.get('message', 'N/A')}")
                            elif msg_type == "error":
                                logger.error(f"❌ [ERROR] {data.get('error_type', 'unknown')}: {data.get('message', 'N/A')}")
                            elif msg_type == "diagnostic":
                                logger.info(f"🔍 [DIAGNOSTIC] {data.get('level', 'info')}: {data.get('message', 'N/A')}")
                            elif msg_type == "eos":
                                # 🔧 ENHANCED EOS HANDLING - Process server EOS confirmation
                                stats = data.get("stats", {})
                                logger.info(f"📋 [EOS_CONFIRMED] Server processed EOS - chunks:{stats.get('totalChunks', 'N/A')} "
                                          f"asr:{stats.get('asrEvents', 'N/A')} ser:{stats.get('serEvents', 'N/A')}")
                            else:
                                logger.info(f"📥 [UNKNOWN] type={msg_type} keys={list(data.keys())}")
                                
                        except json.JSONDecodeError:
                            logger.warning("📥 [NON_JSON] Raw message received")
                            
                except ConnectionClosed:
                    logger.info("📥 [LISTENER] Connection closed")
                except Exception as e:
                    logger.error(f"❌ [LISTENER] Error: {e}")
                    
            # Start message listener
            listener_task = asyncio.create_task(message_listener())
            
            # Generate and send test audio chunks
            sample_rate = 16000
            chunk_duration = 0.02  # 20ms chunks
            chunk_samples = int(sample_rate * chunk_duration)
            
            logger.info(f"🎵 Generating test audio chunks ({chunk_samples} samples per chunk)")
            
            for seq in range(1, 51):  # Send 50 chunks (1000ms of audio) 
                # Generate speech-like audio with multiple frequencies
                t = np.linspace(0, chunk_duration, chunk_samples, False)
                
                # Create more speech-like audio with varying frequencies
                frequency_base = 150 + 50 * np.sin(seq * 0.5)  # Varying fundamental frequency like speech
                harmonics = (np.sin(2 * np.pi * frequency_base * t) * 0.6 +
                           np.sin(2 * np.pi * frequency_base * 2 * t) * 0.3 +
                           np.sin(2 * np.pi * frequency_base * 3 * t) * 0.1)
                
                # Add some noise to make it more speech-like
                noise = np.random.normal(0, 0.05, chunk_samples)
                audio_data = harmonics + noise
                
                # Normalize to prevent clipping
                audio_data = audio_data * 0.5
                
                # Convert to int16 PCM
                audio_int16 = (audio_data * 32767).astype(np.int16)
                audio_bytes = audio_int16.tobytes()
                
                # Send audio chunk in correct format
                message = {
                    "type": "audio_chunk",
                    "seq": seq,
                    "pcm16": base64.b64encode(audio_bytes).decode('utf-8'),
                    "sampleRate": sample_rate,
                    "timeMs": seq * chunk_duration * 1000  # ms
                }
                
                await websocket.send(json.dumps(message))
                logger.info(f"📤 Sent audio chunk seq={seq} ({len(audio_bytes)} bytes)")
                
                # Wait a bit between chunks to simulate real-time
                await asyncio.sleep(0.1)
            
            # Send EOS (End of Speech) to trigger final processing
            await websocket.send(json.dumps({"type": "eos"}))
            logger.info("📤 Sent EOS message to trigger final ASR/SER processing")
            
            # 🔧 ENHANCED EOS WAIT - Let background listener handle messages
            logger.info("⏳ [EOS_WAIT] Waiting for final processing (background listener active)...")
            await asyncio.sleep(10.0)  # Wait 10 seconds for final processing
            
            # Send stop message  
            await websocket.send(json.dumps({"type": "stop"}))
            logger.info("📤 Sent stop message")
                
            # Keep connection alive longer for processing
            logger.info("⏳ Keeping connection alive for final processing...")
            await asyncio.sleep(3)  # Wait for any remaining processing
            
            # Cancel the message listener
            listener_task.cancel()
            try:
                await listener_task
            except asyncio.CancelledError:
                logger.info("📥 [LISTENER] Background listener cancelled")
                
            logger.info("✅ Test completed successfully")
            
    except ConnectionClosed as e:
        logger.error(f"❌ WebSocket connection closed: {e}")
    except Exception as e:
        logger.error(f"❌ WebSocket test failed: {e}")

if __name__ == "__main__":
    asyncio.run(test_websocket_connection())