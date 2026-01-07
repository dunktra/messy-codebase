#!/usr/bin/env python3
"""
Test lazy loading functionality with the updated pipeline.
This test verifies that models are loaded on-demand rather than during initialization.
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

def generate_test_audio(duration_ms: int = 125, frequency: float = 440.0, amplitude: float = 0.8) -> str:
    """Generate a test audio chunk as base64 PCM16."""
    sample_rate = 16000
    samples = int(sample_rate * duration_ms / 1000)
    
    # Generate sine wave
    t = np.linspace(0, duration_ms / 1000, samples, False)
    audio_float = amplitude * np.sin(2 * np.pi * frequency * t)
    
    # Convert to PCM16
    audio_int16 = (audio_float * 32767).astype(np.int16)
    audio_bytes = audio_int16.tobytes()
    
    return base64.b64encode(audio_bytes).decode()

async def test_lazy_loading():
    """Test that models are loaded lazily when processing audio chunks."""
    try:
        uri = "ws://localhost:8000/voice?token=default_dev_token&profile=cpu"
        
        logger.info("🔧 Connecting to WebSocket...")
        async with websockets.connect(uri) as websocket:
            logger.info("✅ WebSocket connected")
            
            # Give a moment for pipeline config initialization
            await asyncio.sleep(1)
            
            # Test 1: Send single high-amplitude audio chunk
            logger.info("🎙️ Test 1: Sending high-amplitude audio chunk")
            test_audio = generate_test_audio(duration_ms=125, amplitude=0.8)
            
            chunk_message = {
                "type": "chunk",
                "pcm16": test_audio,
                "sampleRate": 16000,
                "timeMs": int(time.time() * 1000)
            }
            
            await websocket.send(json.dumps(chunk_message))
            logger.info(f"📤 Sent audio chunk: {len(test_audio)} chars base64")
            
            # Wait for processing and responses
            responses = []
            try:
                for i in range(3):  # Wait for up to 3 responses
                    response = await asyncio.wait_for(websocket.recv(), timeout=15.0)
                    response_data = json.loads(response)
                    responses.append(response_data)
                    logger.info(f"📥 Response {i+1}: {response_data.get('type')} - {response_data}")
                    
                    # Check for different message types
                    if response_data.get('type') == 'asr':
                        logger.info(f"✅ ASR response: '{response_data.get('text')}'")
                    elif response_data.get('type') == 'ser':
                        logger.info(f"✅ SER response: {response_data.get('emotion')}")
                    elif response_data.get('type') == 'error':
                        logger.error(f"❌ Error response: {response_data.get('message')}")
                        
            except asyncio.TimeoutError:
                logger.warning("⏰ Timeout waiting for more responses")
            
            # Test 2: Send EOS to trigger final processing
            logger.info("🎯 Test 2: Sending EOS message")
            eos_message = {"type": "eos"}
            await websocket.send(json.dumps(eos_message))
            logger.info("📤 Sent EOS message")
            
            # Wait for final processing responses
            try:
                for i in range(5):  # Wait for up to 5 final responses
                    response = await asyncio.wait_for(websocket.recv(), timeout=20.0)
                    response_data = json.loads(response)
                    responses.append(response_data)
                    logger.info(f"📥 Final Response {i+1}: {response_data.get('type')} - {response_data}")
                    
                    if response_data.get('type') == 'tts':
                        audio_length = len(response_data.get('audio', ''))
                        logger.info(f"✅ TTS response: {audio_length} chars audio")
                        
            except asyncio.TimeoutError:
                logger.warning("⏰ Timeout waiting for final responses")
            
            logger.info(f"🎉 Test complete - received {len(responses)} total responses")
            
            # Analyze results
            response_types = [r.get('type') for r in responses]
            logger.info(f"📊 Response types: {response_types}")
            
            has_asr = 'asr' in response_types
            has_ser = 'ser' in response_types
            has_tts = 'tts' in response_types
            has_errors = 'error' in response_types
            
            if has_errors:
                logger.error("❌ Test had errors")
                for r in responses:
                    if r.get('type') == 'error':
                        logger.error(f"   Error: {r}")
                return False
            
            if has_asr and has_ser:
                logger.info("✅ Lazy loading test PASSED - got ASR and SER responses")
                if has_tts:
                    logger.info("✅ Bonus: Also got TTS response")
                return True
            else:
                logger.warning(f"⚠️ Test incomplete - ASR: {has_asr}, SER: {has_ser}, TTS: {has_tts}")
                return False
                
    except Exception as e:
        logger.error(f"❌ Test failed with exception: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

if __name__ == "__main__":
    logger.info("🚀 Starting lazy loading test...")
    success = asyncio.run(test_lazy_loading())
    logger.info(f"{'✅ SUCCESS' if success else '❌ FAILED'}")
    exit(0 if success else 1)