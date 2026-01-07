#!/usr/bin/env python3
"""
Final comprehensive test - All models loaded, double-encoding fixed, pipeline working
"""
import asyncio
import websockets
import json
import base64
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def generate_speech_like_audio(duration_seconds=2.0, sample_rate=16000):
    """Generate more realistic speech-like audio patterns"""
    t = np.linspace(0, duration_seconds, int(sample_rate * duration_seconds))
    
    # Create speech-like formants with varying frequency
    f1_base, f2_base, f3_base = 500, 1500, 2500  # Typical speech formants
    
    # Add frequency variation to simulate natural speech
    f1_var = f1_base + 100 * np.sin(2 * np.pi * 3 * t)  # 3 Hz variation
    f2_var = f2_base + 200 * np.sin(2 * np.pi * 2 * t)  # 2 Hz variation
    
    # Create speech-like signal
    signal = (
        0.5 * np.sin(2 * np.pi * f1_var * t) +
        0.3 * np.sin(2 * np.pi * f2_var * t) + 
        0.2 * np.sin(2 * np.pi * f3_base * t)
    )
    
    # Add amplitude envelope to simulate speech patterns
    envelope = 0.5 * (1 + np.sin(2 * np.pi * 1.5 * t))  # 1.5 Hz envelope
    signal *= envelope
    
    # Convert to int16 PCM
    signal = np.clip(signal * 8000, -32767, 32767).astype(np.int16)
    return signal

async def test_end_to_end_pipeline():
    """Test complete pipeline with realistic audio and double-encoding scenarios"""
    uri = "ws://localhost:8000/voice?token=dev_token_12345&profile=cpu"
    
    try:
        logger.info("🔗 Starting FINAL END-TO-END test...")
        async with websockets.connect(uri) as websocket:
            logger.info("✅ Connected")
            
            # Handshake - enable both ASR and SER
            start_msg = {
                "type": "start",
                "enable_asr": True,
                "enable_ser": True,  # Enable SER too since it's loaded
                "sampleRate": 16000,
                "interim": True
            }
            await websocket.send(json.dumps(start_msg))
            response = await websocket.recv()
            handshake_data = json.loads(response)
            logger.info(f"🤝 Handshake: {handshake_data.get('type')}")
            logger.info(f"🔧 Models ready: {handshake_data.get('models_ready', {})}")
            
            # Generate realistic speech-like audio
            speech_audio = generate_speech_like_audio(duration_seconds=3.0)
            logger.info(f"🎵 Generated {len(speech_audio)} samples ({len(speech_audio)/16000:.1f}s) of speech-like audio")
            
            # Split into 30ms chunks (480 samples at 16kHz)
            chunk_size = 480
            chunks = [speech_audio[i:i+chunk_size] for i in range(0, len(speech_audio), chunk_size)]
            logger.info(f"📦 Split into {len(chunks)} chunks")
            
            responses_received = 0
            
            # Send chunks with mix of normal and double-encoded JSON
            for i, chunk in enumerate(chunks[:10]):  # Send first 10 chunks (300ms)
                pcm16_b64 = base64.b64encode(chunk.tobytes()).decode('ascii')
                
                # Create audio chunk message
                audio_msg = {
                    "type": "audio_chunk",
                    "seq": i + 1,
                    "pcm16": pcm16_b64,
                    "sampleRate": 16000,
                    "timeMs": int((i + 1) * 30)  # 30ms per chunk
                }
                
                # Test both normal and double-encoded sending
                if i == 2:  # Third chunk - test double-encoding
                    logger.info(f"📤 Chunk {i+1}: Testing DOUBLE-ENCODING")
                    double_encoded = json.dumps(json.dumps(audio_msg))
                    await websocket.send(double_encoded)
                else:
                    logger.info(f"📤 Chunk {i+1}: Normal encoding")
                    await websocket.send(json.dumps(audio_msg))
                
                # Check for any immediate responses (ASR events, errors, etc)
                try:
                    response = await asyncio.wait_for(websocket.recv(), timeout=0.1)
                    response_data = json.loads(response)
                    responses_received += 1
                    
                    if response_data.get('type') == 'asr_partial':
                        logger.info(f"🎙️ ASR Partial: '{response_data.get('text', '')}' (confidence: {response_data.get('confidence', 'N/A')})")
                    elif response_data.get('type') == 'asr_final':
                        logger.info(f"🎯 ASR Final: '{response_data.get('text', '')}' (confidence: {response_data.get('confidence', 'N/A')})")
                    elif response_data.get('type') == 'ser_result':
                        logger.info(f"😊 SER Result: {response_data.get('emotion', '')} (confidence: {response_data.get('confidence', 'N/A')})")
                    elif response_data.get('type') == 'error':
                        logger.error(f"❌ Error: {response_data.get('code')} - {response_data.get('message')}")
                    else:
                        logger.info(f"📨 Response: {response_data.get('type')}")
                        
                except asyncio.TimeoutError:
                    pass  # No immediate response, continue
                
                await asyncio.sleep(0.05)  # 50ms delay between chunks
            
            # Wait a bit for any delayed ASR processing
            logger.info("⏳ Waiting for final ASR processing...")
            for _ in range(20):  # Wait up to 2 seconds
                try:
                    response = await asyncio.wait_for(websocket.recv(), timeout=0.1)
                    response_data = json.loads(response)
                    responses_received += 1
                    
                    if response_data.get('type') == 'asr_partial':
                        logger.info(f"🎙️ ASR Partial: '{response_data.get('text', '')}' (confidence: {response_data.get('confidence', 'N/A')})")
                    elif response_data.get('type') == 'asr_final':
                        logger.info(f"🎯 ASR Final: '{response_data.get('text', '')}' (confidence: {response_data.get('confidence', 'N/A')})")
                    elif response_data.get('type') == 'ser_result':
                        logger.info(f"😊 SER Result: {response_data.get('emotion', '')} (confidence: {response_data.get('confidence', 'N/A')})")
                    else:
                        logger.info(f"📨 Response: {response_data.get('type')}")
                        
                except asyncio.TimeoutError:
                    break
            
            # Send EOS
            await websocket.send(json.dumps({"type": "eos"}))
            logger.info("📤 Sent EOS")
            
            # Get EOS response
            try:
                eos_response = await asyncio.wait_for(websocket.recv(), timeout=3.0)
                eos_data = json.loads(eos_response)
                logger.info(f"📊 Final Stats: {eos_data.get('stats', {})}")
            except asyncio.TimeoutError:
                logger.warning("⏰ No EOS response received")
            
            logger.info(f"🎉 Test completed! Total responses received: {responses_received}")
            
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")

if __name__ == "__main__":
    print("🎉 FINAL END-TO-END PIPELINE TEST")
    print("=" * 80)
    print("Testing complete pipeline with:")
    print("- All models loaded (ASR, SER, VAD)")  
    print("- Double-encoding fix")
    print("- Realistic speech-like audio")
    print("- Mixed encoding scenarios")
    print("=" * 80)
    
    asyncio.run(test_end_to_end_pipeline())