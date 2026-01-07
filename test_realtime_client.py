#!/usr/bin/env python3
"""
Real-time WebSocket test client with proper message format.
Tests 10-second acceptance criteria for ASR partials and SER per-chunk events.
"""
import asyncio
import websockets
import json
import base64
import numpy as np
import time
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class RealTimeVoiceClient:
    def __init__(self, uri="ws://localhost:8000/voice?token=dev_token_12345&profile=cpu"):
        self.uri = uri
        self.websocket = None
        self.asr_events = []
        self.ser_events = []
        self.heartbeat_stats = {}
        
    async def connect(self):
        """Connect to WebSocket and send start handshake."""
        self.websocket = await websockets.connect(self.uri)
        logger.info("🔗 Connected to WebSocket")
        
        # Send proper start handshake
        start_msg = {
            "type": "start",
            "asr": True,
            "ser": True,
            "interim": True,
            "sampleRate": 16000
        }
        
        await self.websocket.send(json.dumps(start_msg))
        logger.info("📤 Sent start handshake")
        
    async def generate_test_audio(self, duration_seconds=10, chunk_size_ms=20):
        """Generate realistic test audio with speech-like characteristics."""
        sample_rate = 16000
        chunk_samples = int(sample_rate * chunk_size_ms / 1000)
        total_chunks = int(duration_seconds * 1000 / chunk_size_ms)
        
        logger.info(f"🎵 Generating {duration_seconds}s of test audio in {total_chunks} chunks of {chunk_size_ms}ms each")
        
        for seq in range(1, total_chunks + 1):
            # Generate speech-like audio (multiple frequency components)
            t = np.linspace(0, chunk_size_ms/1000, chunk_samples, False)
            
            # Mix multiple frequencies to simulate speech formants
            freq1 = 250 + 50 * np.sin(2 * np.pi * 0.5 * seq * chunk_size_ms / 1000)  # Varying fundamental
            freq2 = 800 + 200 * np.sin(2 * np.pi * 0.3 * seq * chunk_size_ms / 1000)  # First formant
            freq3 = 1800 + 400 * np.sin(2 * np.pi * 0.7 * seq * chunk_size_ms / 1000)  # Second formant
            
            # Create composite signal
            audio_float = (
                0.4 * np.sin(2 * np.pi * freq1 * t) +
                0.3 * np.sin(2 * np.pi * freq2 * t) +
                0.2 * np.sin(2 * np.pi * freq3 * t) +
                0.1 * np.random.normal(0, 0.1, len(t))  # Add some noise
            )
            
            # Apply envelope to make it more speech-like
            envelope = np.exp(-2 * (t - chunk_size_ms/2000)**2 / (chunk_size_ms/1000)**2)
            audio_float *= envelope
            
            # Convert to int16 (ensure little-endian)
            audio_int16 = (audio_float * 32767 * 0.7).astype(np.int16)
            
            # Encode Int16 → base64 exactly as server expects  
            audio_bytes = audio_int16.tobytes()  # numpy arrays are already little-endian by default
            pcm16_b64 = base64.b64encode(audio_bytes).decode('ascii')
            
            # Create proper audio_chunk message with EXACT keys server expects
            chunk_msg = {
                "type": "audio_chunk",
                "seq": seq,
                "pcm16": pcm16_b64,          # REQUIRED: key name must be 'pcm16'
                "sampleRate": sample_rate,   # REQUIRED: 'sampleRate' (camelCase)
                "timeMs": int(time.time() * 1000)  # REQUIRED: 'timeMs' unix ms
            }
            
            await self.websocket.send(json.dumps(chunk_msg))
            
            if seq % 25 == 0:  # Log every 500ms
                logger.info(f"📤 Sent chunk {seq}/{total_chunks} ({seq*chunk_size_ms}ms)")
            
            # Wait for real-time playback
            await asyncio.sleep(chunk_size_ms / 1000)
            
        logger.info(f"🎵 Finished sending {total_chunks} audio chunks")
        
    async def send_eos(self):
        """Send end of speech signal."""
        eos_msg = {"type": "eos"}
        await self.websocket.send(json.dumps(eos_msg))
        logger.info("📤 Sent EOS")
        
    async def listen_for_responses(self):
        """Listen for server responses."""
        try:
            while True:
                response = await asyncio.wait_for(self.websocket.recv(), timeout=1.0)
                msg = json.loads(response)
                
                msg_type = msg.get('type')
                
                if msg_type in ['asr_interim', 'asr']:
                    self.asr_events.append(msg)
                    partial_str = " (partial)" if msg.get('partial', False) else " (final)"
                    logger.info(f"📥 ASR{partial_str}: \"{msg.get('text', '')}\"")
                    
                elif msg_type == 'ser':
                    self.ser_events.append(msg)
                    logger.info(f"📥 SER: {msg.get('emotion', 'unknown')} ({msg.get('confidence', 0):.2f})")
                    
                elif msg_type == 'heartbeat':
                    self.heartbeat_stats = msg.get('stats', {})
                    logger.info(f"💓 Heartbeat: ASR={self.heartbeat_stats.get('asrEventsOut', 0)}, SER={self.heartbeat_stats.get('serEventsOut', 0)}")
                    
                elif msg_type == 'error':
                    logger.error(f"❌ Server error: {msg.get('code', 'unknown')} - {msg.get('message', '')}")
                    
                else:
                    logger.debug(f"📥 Other message: {msg_type}")
                    
        except asyncio.TimeoutError:
            # Normal timeout
            pass
        except websockets.exceptions.ConnectionClosed:
            logger.info("📡 WebSocket connection closed")
        except Exception as e:
            logger.error(f"❌ Listen error: {e}")
            
    async def run_test(self, duration_seconds=10):
        """Run the complete test."""
        start_time = time.time()
        
        try:
            await self.connect()
            
            # Start listening task
            listen_task = asyncio.create_task(self.listen_for_responses())
            
            # Generate and send audio
            await self.generate_test_audio(duration_seconds)
            
            # Send EOS
            await self.send_eos()
            
            # Wait a bit more for final responses
            logger.info("⏳ Waiting for final responses...")
            await asyncio.sleep(3)
            
            # Stop listening
            listen_task.cancel()
            
        except Exception as e:
            logger.error(f"❌ Test error: {e}")
        finally:
            if self.websocket:
                await self.websocket.close()
                
        # Report results
        test_duration = time.time() - start_time
        self.report_results(test_duration)
        
    def report_results(self, test_duration):
        """Report test results."""
        logger.info("📊 TEST RESULTS:")
        logger.info(f"Test duration: {test_duration:.1f}s")
        logger.info(f"ASR events received: {len(self.asr_events)}")
        logger.info(f"SER events received: {len(self.ser_events)}")
        
        if self.heartbeat_stats:
            logger.info(f"Heartbeat stats: {self.heartbeat_stats}")
        
        # Check acceptance criteria
        asr_count = self.heartbeat_stats.get('asrEventsOut', len(self.asr_events))
        ser_count = self.heartbeat_stats.get('serEventsOut', len(self.ser_events))
        
        asr_passed = asr_count > 0
        ser_passed = ser_count > 0
        
        logger.info("🎯 ACCEPTANCE CRITERIA:")
        logger.info(f"✅ ASR events > 0: {asr_passed} (got {asr_count})" if asr_passed else f"❌ ASR events > 0: {asr_passed} (got {asr_count})")
        logger.info(f"✅ SER events > 0: {ser_passed} (got {ser_count})" if ser_passed else f"❌ SER events > 0: {ser_passed} (got {ser_count})")
        
        overall_passed = asr_passed and ser_passed
        logger.info(f"🎉 OVERALL RESULT: {'PASSED' if overall_passed else 'FAILED'}")
        
        return overall_passed

async def main():
    """Main test function."""
    logger.info("🚀 Starting real-time voice processing test")
    
    client = RealTimeVoiceClient()
    success = await client.run_test(duration_seconds=10)
    
    if success:
        logger.info("✅ All tests passed!")
        exit(0)
    else:
        logger.info("❌ Some tests failed!")
        exit(1)

if __name__ == "__main__":
    asyncio.run(main())