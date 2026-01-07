#!/usr/bin/env python3
"""
Comprehensive end-to-end test for ASR and SER responses.
Tests audio chunk queueing, model loading, and guaranteed responses.
"""
import asyncio
import json
import base64
import numpy as np
import websockets
import logging
import time

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def generate_speech_audio(duration_ms: int = 2000, frequency: float = 440.0, amplitude: float = 0.7) -> list:
    """Generate multiple realistic speech-like audio chunks."""
    sample_rate = 16000
    total_samples = int(sample_rate * duration_ms / 1000)
    chunk_size = 1600  # 100ms chunks
    
    chunks = []
    for i in range(0, total_samples, chunk_size):
        chunk_samples = min(chunk_size, total_samples - i)
        
        # Generate varied frequency speech-like signal
        t = np.linspace(i / sample_rate, (i + chunk_samples) / sample_rate, chunk_samples, False)
        
        # Simulate speech with multiple harmonics and amplitude variation
        base_freq = frequency + 50 * np.sin(2 * np.pi * 2 * t[0])  # Slow frequency variation
        audio_float = amplitude * (
            0.6 * np.sin(2 * np.pi * base_freq * t) +           # Fundamental
            0.3 * np.sin(2 * np.pi * base_freq * 2 * t) +       # 2nd harmonic
            0.1 * np.sin(2 * np.pi * base_freq * 3 * t)         # 3rd harmonic
        )
        
        # Add some amplitude variation
        envelope = 0.8 + 0.2 * np.sin(2 * np.pi * 0.5 * t)
        audio_float *= envelope
        
        # Convert to PCM16
        audio_int16 = (audio_float * 32767 * 0.8).astype(np.int16)  # 80% max to avoid clipping
        audio_bytes = audio_int16.tobytes()
        
        chunks.append(base64.b64encode(audio_bytes).decode())
    
    return chunks

async def test_end_to_end_responses():
    """Test that server responds with both ASR and SER messages."""
    try:
        uri = "ws://localhost:8000/voice?token=default_dev_token&profile=cpu"
        
        logger.info("🚀 Starting end-to-end response test...")
        
        # Set a longer timeout for model loading
        timeout = 180  # 3 minutes to allow for model loading
        
        async with websockets.connect(uri, ping_interval=60, ping_timeout=30) as websocket:
            logger.info("✅ WebSocket connected")
            
            # Generate realistic speech audio chunks
            logger.info("🎵 Generating speech-like audio chunks...")
            audio_chunks = generate_speech_audio(duration_ms=2000, frequency=200, amplitude=0.8)
            logger.info(f"📦 Generated {len(audio_chunks)} audio chunks")
            
            # Send multiple audio chunks to trigger processing
            logger.info("📤 Sending audio chunks...")
            start_time = time.time()
            
            for i, chunk_data in enumerate(audio_chunks):
                chunk_message = {
                    "type": "chunk",
                    "pcm16": chunk_data,
                    "sampleRate": 16000,
                    "timeMs": int((start_time + i * 0.1) * 1000)  # 100ms apart
                }
                
                await websocket.send(json.dumps(chunk_message))
                logger.info(f"📤 Sent chunk {i+1}/{len(audio_chunks)}: {len(chunk_data)} chars")
                
                # Small delay between chunks to simulate real audio
                await asyncio.sleep(0.1)
            
            logger.info("📤 All chunks sent, sending EOS...")
            
            # Send EOS message
            eos_message = {"type": "eos"}
            await websocket.send(json.dumps(eos_message))
            logger.info("📤 EOS sent")
            
            # Collect responses with extended timeout
            responses = []
            asr_responses = []
            ser_responses = []
            
            try:
                while len(responses) < 10:  # Wait for up to 10 responses
                    response = await asyncio.wait_for(websocket.recv(), timeout=60.0)
                    response_data = json.loads(response)
                    responses.append(response_data)
                    
                    msg_type = response_data.get('type')
                    logger.info(f"📥 Response {len(responses)}: {msg_type} - {response_data}")
                    
                    if msg_type == 'asr':
                        asr_responses.append(response_data)
                        logger.info(f"✅ ASR: '{response_data.get('text')}' (partial={response_data.get('partial')})")
                    elif msg_type == 'ser':
                        ser_responses.append(response_data)
                        logger.info(f"✅ SER: {response_data.get('emotion')} (confidence={response_data.get('confidence')})")
                    elif msg_type == 'tts':
                        audio_length = len(response_data.get('audio', ''))
                        logger.info(f"✅ TTS: {audio_length} chars audio")
                    elif msg_type == 'error':
                        logger.error(f"❌ Error: {response_data}")
                        
            except asyncio.TimeoutError:
                logger.info("⏰ Response collection timeout - analyzing results...")
            
            # Analysis
            total_responses = len(responses)
            total_asr = len(asr_responses)
            total_ser = len(ser_responses)
            
            logger.info("=" * 60)
            logger.info("📊 RESPONSE ANALYSIS")
            logger.info("=" * 60)
            logger.info(f"Total responses received: {total_responses}")
            logger.info(f"ASR responses: {total_asr}")
            logger.info(f"SER responses: {total_ser}")
            
            if asr_responses:
                logger.info("ASR Messages:")
                for i, asr in enumerate(asr_responses):
                    logger.info(f"  {i+1}. '{asr.get('text')}' (partial={asr.get('partial')})")
            
            if ser_responses:
                logger.info("SER Messages:")
                for i, ser in enumerate(ser_responses):
                    logger.info(f"  {i+1}. {ser.get('emotion')} (confidence={ser.get('confidence')})")
            
            # Success criteria
            success = total_asr >= 1 and total_ser >= 1
            
            if success:
                logger.info("🎉 SUCCESS: Received both ASR and SER responses!")
                return True
            else:
                logger.error(f"❌ FAILURE: Expected ASR>=1 and SER>=1, got ASR={total_asr}, SER={total_ser}")
                return False
                
    except Exception as e:
        logger.error(f"❌ Test failed with exception: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

async def test_model_loading_sequence():
    """Test that first chunk triggers model loading in correct sequence."""
    try:
        uri = "ws://localhost:8000/voice?token=default_dev_token&profile=cpu"
        
        logger.info("🔧 Testing model loading sequence...")
        
        async with websockets.connect(uri, ping_interval=60, ping_timeout=30) as websocket:
            logger.info("✅ WebSocket connected")
            
            # Send one high-amplitude chunk to trigger model loading
            test_audio = generate_speech_audio(duration_ms=500, frequency=300, amplitude=0.9)[0]
            
            chunk_message = {
                "type": "chunk",
                "pcm16": test_audio,
                "sampleRate": 16000,
                "timeMs": int(time.time() * 1000)
            }
            
            logger.info("📤 Sending single test chunk to trigger model loading...")
            await websocket.send(json.dumps(chunk_message))
            
            # Wait a bit then send EOS
            await asyncio.sleep(2)
            eos_message = {"type": "eos"}
            await websocket.send(json.dumps(eos_message))
            logger.info("📤 EOS sent")
            
            # Check for any responses
            try:
                response = await asyncio.wait_for(websocket.recv(), timeout=120.0)
                logger.info(f"📥 Got response: {response}")
                return True
            except asyncio.TimeoutError:
                logger.warning("⏰ No response received within 2 minutes")
                return False
                
    except Exception as e:
        logger.error(f"❌ Model loading test failed: {e}")
        return False

if __name__ == "__main__":
    async def main():
        logger.info("🚀 Running comprehensive end-to-end tests...")
        
        # Test 1: Model loading sequence
        logger.info("\n" + "="*50)
        logger.info("TEST 1: Model Loading Sequence")
        logger.info("="*50)
        test1_success = await test_model_loading_sequence()
        
        await asyncio.sleep(5)  # Brief pause between tests
        
        # Test 2: Complete end-to-end responses
        logger.info("\n" + "="*50)
        logger.info("TEST 2: End-to-End Responses")
        logger.info("="*50)
        test2_success = await test_end_to_end_responses()
        
        # Summary
        logger.info("\n" + "="*50)
        logger.info("FINAL RESULTS")
        logger.info("="*50)
        logger.info(f"Model Loading Test: {'✅ PASS' if test1_success else '❌ FAIL'}")
        logger.info(f"E2E Response Test: {'✅ PASS' if test2_success else '❌ FAIL'}")
        
        overall_success = test1_success and test2_success
        logger.info(f"Overall: {'🎉 SUCCESS' if overall_success else '❌ FAILURE'}")
        
        return overall_success
    
    success = asyncio.run(main())
    exit(0 if success else 1)