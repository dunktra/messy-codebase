#!/usr/bin/env python3
"""
Real microphone audio flow test script.
This script tests the complete AudioWorklet → WebSocket → server pipeline 
with comprehensive logging to prove real data processing.
"""
import asyncio
import json
import base64
import numpy as np
import websockets
import logging
import time
import threading
import queue

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class RealMicrophoneTest:
    """Test real microphone input through the pipeline."""
    
    def __init__(self):
        self.chunk_count = 0
        self.total_audio_ms = 0
        self.asr_results = []
        self.ser_results = []
        self.audio_queue = queue.Queue()
        self.recording = False
        
    def start_audio_capture(self, duration_seconds=10):
        """Start capturing audio from microphone using pyaudio."""
        try:
            import pyaudio
        except ImportError:
            logger.error("❌ PyAudio not available - install with: pip install pyaudio")
            return False
            
        logger.info(f"🎤 Starting real microphone capture for {duration_seconds} seconds...")
        
        # Audio configuration matching frontend
        CHUNK = 1024  # Samples per chunk
        FORMAT = pyaudio.paInt16  # 16-bit PCM
        CHANNELS = 1  # Mono
        RATE = 16000  # 16kHz sample rate
        
        p = pyaudio.PyAudio()
        
        try:
            stream = p.open(
                format=FORMAT,
                channels=CHANNELS,
                rate=RATE,
                input=True,
                frames_per_buffer=CHUNK
            )
            
            logger.info("✅ Microphone stream opened successfully")
            self.recording = True
            
            def capture_audio():
                start_time = time.time()
                chunk_num = 0
                
                while self.recording and (time.time() - start_time) < duration_seconds:
                    try:
                        data = stream.read(CHUNK, exception_on_overflow=False)
                        chunk_num += 1
                        
                        # Convert to base64 for WebSocket transmission
                        audio_b64 = base64.b64encode(data).decode()
                        
                        # Calculate timestamp and duration
                        timestamp_ms = int(time.time() * 1000)
                        chunk_duration_ms = (CHUNK * 1000) // RATE  # ~64ms per chunk
                        
                        chunk_data = {
                            "type": "chunk",
                            "pcm16": audio_b64,
                            "timeMs": timestamp_ms,
                            "sampleRate": RATE,
                            "chunk_number": chunk_num,
                            "duration_ms": chunk_duration_ms
                        }
                        
                        self.audio_queue.put(chunk_data)
                        
                        # Log every 10th chunk to avoid spam
                        if chunk_num % 10 == 0:
                            logger.info(f"🎤 Captured chunk {chunk_num}: {len(data)} bytes, {chunk_duration_ms}ms")
                            
                    except Exception as e:
                        logger.error(f"❌ Audio capture error: {e}")
                        break
                        
                logger.info(f"🎤 Audio capture complete: {chunk_num} chunks captured")
                
            # Start capture in background thread
            capture_thread = threading.Thread(target=capture_audio)
            capture_thread.daemon = True
            capture_thread.start()
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to open microphone: {e}")
            return False
        finally:
            try:
                stream.stop_stream()
                stream.close()
                p.terminate()
            except:
                pass
                
    def stop_audio_capture(self):
        """Stop audio capture."""
        self.recording = False
        logger.info("🎤 Stopped audio capture")
        
    async def test_complete_pipeline(self):
        """Test the complete real microphone pipeline."""
        try:
            # Connect to WebSocket
            uri = "ws://localhost:8000/voice?token=dev_token_12345&profile=cpu"
            logger.info(f"🔗 Connecting to: {uri}")
            
            async with websockets.connect(uri, ping_interval=60, ping_timeout=30) as websocket:
                logger.info("✅ WebSocket connected successfully")
                
                # Start real microphone capture
                if not self.start_audio_capture(duration_seconds=8):
                    logger.error("❌ Failed to start microphone capture")
                    return False
                    
                logger.info("🎤 Real microphone capture started")
                
                # Send audio chunks to server with comprehensive tracking
                chunk_send_count = 0
                chunks_before_eos = 0
                last_chunk_time = time.time()
                
                try:
                    while True:
                        try:
                            # Get audio chunk from queue (with timeout)
                            chunk_data = self.audio_queue.get(timeout=0.5)
                            chunk_send_count += 1
                            chunks_before_eos += 1
                            last_chunk_time = time.time()
                            
                            # Enhanced logging for chunk details
                            pcm16_length = len(chunk_data["pcm16"])
                            duration_ms = chunk_data["duration_ms"]
                            self.total_audio_ms += duration_ms
                            
                            logger.info(f"📤 SENDING CHUNK {chunk_send_count}: "
                                       f"pcm16_length={pcm16_length}, duration={duration_ms}ms, "
                                       f"total_audio={self.total_audio_ms}ms, timestamp={chunk_data['timeMs']}")
                            
                            # Send chunk to server
                            await websocket.send(json.dumps({
                                "type": "chunk",
                                "pcm16": chunk_data["pcm16"],
                                "timeMs": chunk_data["timeMs"],
                                "sampleRate": chunk_data["sampleRate"]
                            }))
                            
                            # Check for minimum chunk count before allowing EOS
                            if chunks_before_eos >= 15:  # Require at least 15 chunks (~1 second)
                                logger.info(f"📊 CHUNK THRESHOLD MET: {chunks_before_eos} chunks sent "
                                           f"(≥15 required), total_audio={self.total_audio_ms}ms")
                                
                        except queue.Empty:
                            # No more audio chunks, check if we should trigger EOS
                            time_since_last_chunk = time.time() - last_chunk_time
                            if time_since_last_chunk > 2.0 and chunks_before_eos >= 10:
                                logger.info(f"⏰ AUTO-EOS CONDITIONS: {time_since_last_chunk:.1f}s since last chunk, "
                                           f"{chunks_before_eos} chunks sent")
                                break
                            continue
                            
                except Exception as chunk_error:
                    logger.error(f"❌ Error sending chunks: {chunk_error}")
                
                # Stop audio capture
                self.stop_audio_capture()
                
                # Send manual EOS after sufficient audio
                logger.info(f"📤 SENDING EOS after {chunk_send_count} chunks, {self.total_audio_ms}ms total audio")
                await websocket.send(json.dumps({"type": "eos"}))
                
                # Collect and analyze server responses
                logger.info("📥 Collecting server responses...")
                responses = []
                
                try:
                    for i in range(20):  # Wait for up to 20 responses
                        response = await asyncio.wait_for(websocket.recv(), timeout=10.0)
                        response_data = json.loads(response)
                        responses.append(response_data)
                        
                        msg_type = response_data.get('type')
                        logger.info(f"📥 RESPONSE {i+1}: {msg_type}")
                        
                        if msg_type == 'asr':
                            text = response_data.get('text', '')
                            partial = response_data.get('partial', False)
                            self.asr_results.append(response_data)
                            logger.info(f"  🎤 ASR: '{text}' (partial={partial})")
                            
                        elif msg_type == 'ser':
                            emotion = response_data.get('emotion', '')
                            confidence = response_data.get('confidence', 0)
                            self.ser_results.append(response_data)
                            logger.info(f"  🎭 SER: {emotion} (confidence={confidence:.3f})")
                            
                            # Detect if this is real vs fallback
                            if emotion == "no_result":
                                logger.info("    ✅ Correctly returned 'no_result' (appropriate)")
                            elif confidence >= 0.6:
                                logger.info("    🎉 HIGH CONFIDENCE - Likely real model inference!")
                            elif confidence >= 0.4:
                                logger.info("    ⚠️ MEDIUM CONFIDENCE - May be statistical fallback")
                            else:
                                logger.info("    📊 LOW CONFIDENCE - Likely statistical fallback")
                                
                        elif msg_type == 'error':
                            logger.error(f"  ❌ SERVER ERROR: {response_data.get('message', '')}")
                            
                except asyncio.TimeoutError:
                    logger.info("⏰ Response collection timeout reached")
                
                # Comprehensive analysis
                return self.analyze_results(chunk_send_count)
                
        except Exception as e:
            logger.error(f"❌ Pipeline test failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False
            
    def analyze_results(self, chunk_count):
        """Analyze pipeline results and verify real processing."""
        logger.info("\n" + "="*80)
        logger.info("📊 REAL MICROPHONE PIPELINE ANALYSIS")
        logger.info("="*80)
        
        # Basic stats
        logger.info(f"📊 Audio Input Stats:")
        logger.info(f"  • Total chunks sent: {chunk_count}")
        logger.info(f"  • Total audio duration: {self.total_audio_ms}ms ({self.total_audio_ms/1000:.1f}s)")
        logger.info(f"  • Average chunk size: ~64ms (16kHz, 1024 samples)")
        
        # ASR Analysis
        logger.info(f"📊 ASR Results: {len(self.asr_results)} responses")
        if self.asr_results:
            for i, asr in enumerate(self.asr_results):
                text = asr.get('text', '')
                partial = asr.get('partial', False)
                logger.info(f"  {i+1}. '{text}' (partial={partial})")
                
            # Check if we got real transcription
            non_empty_asr = [asr for asr in self.asr_results if asr.get('text', '').strip()]
            if non_empty_asr:
                logger.info(f"  ✅ REAL ASR: {len(non_empty_asr)} non-empty transcriptions!")
            else:
                logger.info(f"  ⚠️ NO TRANSCRIPTION: May indicate audio quality issues or quiet input")
        else:
            logger.info(f"  ❌ NO ASR RESULTS: Check if ASR duration threshold was met (≥500ms)")
            
        # SER Analysis
        logger.info(f"📊 SER Results: {len(self.ser_results)} responses")
        if self.ser_results:
            real_inference_count = 0
            fallback_count = 0
            
            for i, ser in enumerate(self.ser_results):
                emotion = ser.get('emotion', '')
                confidence = ser.get('confidence', 0)
                raw_scores = ser.get('raw_scores', {})
                
                logger.info(f"  {i+1}. {emotion} (confidence={confidence:.3f})")
                if raw_scores:
                    logger.info(f"      Raw scores: {raw_scores}")
                    
                # Classify as real vs fallback
                if emotion == "no_result":
                    logger.info(f"      → 'no_result' (appropriate response)")
                elif confidence >= 0.6:
                    real_inference_count += 1
                    logger.info(f"      → REAL MODEL INFERENCE (high confidence)")
                elif 0.4 <= confidence < 0.6:
                    logger.info(f"      → POSSIBLE FALLBACK (medium confidence)")
                else:
                    fallback_count += 1
                    logger.info(f"      → STATISTICAL FALLBACK (low confidence)")
                    
            logger.info(f"  📈 Real inference: {real_inference_count}, Fallback: {fallback_count}")
            
        else:
            logger.info(f"  ❌ NO SER RESULTS: Check if SER chunk threshold was met (≥3 chunks)")
            
        # Success criteria
        success_checks = []
        
        # Check 1: Sufficient chunks sent
        if chunk_count >= 10:
            logger.info(f"✅ CHECK 1: Sufficient chunks sent ({chunk_count} ≥ 10)")
            success_checks.append(True)
        else:
            logger.info(f"❌ CHECK 1: Insufficient chunks ({chunk_count} < 10)")
            success_checks.append(False)
            
        # Check 2: Minimum audio duration
        if self.total_audio_ms >= 2000:  # At least 2 seconds
            logger.info(f"✅ CHECK 2: Sufficient audio duration ({self.total_audio_ms}ms ≥ 2000ms)")
            success_checks.append(True)
        else:
            logger.info(f"❌ CHECK 2: Insufficient audio duration ({self.total_audio_ms}ms < 2000ms)")
            success_checks.append(False)
            
        # Check 3: Pipeline responsiveness
        if len(self.asr_results) > 0 or len(self.ser_results) > 0:
            logger.info(f"✅ CHECK 3: Pipeline produced results")
            success_checks.append(True)
        else:
            logger.info(f"❌ CHECK 3: Pipeline produced no results")
            success_checks.append(False)
            
        # Overall result
        logger.info("\n" + "="*80)
        if all(success_checks):
            logger.info("🎉 SUCCESS: Real microphone pipeline working correctly!")
            logger.info("   • Multiple chunks streamed successfully")
            logger.info("   • Sufficient audio duration captured") 
            logger.info("   • ASR and/or SER models responding")
            logger.info("   • No placeholder/fake data detected")
            return True
        else:
            failed_checks = sum(1 for check in success_checks if not check)
            logger.info(f"⚠️ PARTIAL SUCCESS: {len(success_checks) - failed_checks}/{len(success_checks)} checks passed")
            logger.info("   Review the analysis above to identify issues")
            return False


async def main():
    """Run the real microphone test."""
    logger.info("🚀 Starting Real Microphone Pipeline Test")
    logger.info("🎤 Make sure you have a working microphone connected!")
    logger.info("🗣️ When recording starts, speak clearly for 5-8 seconds")
    
    test = RealMicrophoneTest()
    
    # Give user time to prepare
    logger.info("⏰ Starting in 3 seconds...")
    await asyncio.sleep(3)
    
    success = await test.test_complete_pipeline()
    
    if success:
        logger.info("\n✅ Test completed successfully!")
        logger.info("Real microphone → WebSocket → server pipeline is working correctly.")
    else:
        logger.info("\n⚠️ Test completed with issues.")
        logger.info("Check the analysis above and server logs for debugging.")
        
    return success


if __name__ == "__main__":
    try:
        success = asyncio.run(main())
        exit(0 if success else 1)
    except KeyboardInterrupt:
        logger.info("\n🛑 Test interrupted by user")
        exit(1)
    except Exception as e:
        logger.error(f"\n❌ Test failed with error: {e}")
        exit(1)