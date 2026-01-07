#!/usr/bin/env python3
"""
Test the live client fixes - should now see actual ASR/SER results
"""
import asyncio
import websockets
import json
import base64
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def generate_speech_like_audio(text="Hello, this is a test of speech recognition", duration_seconds=3.0, sample_rate=16000):
    """Generate speech-like audio with multiple formants"""
    t = np.linspace(0, duration_seconds, int(sample_rate * duration_seconds))
    
    # Create speech-like formants with word-like variations
    f1_base, f2_base, f3_base = 500, 1500, 2500  # Typical speech formants
    
    # Add word-like frequency modulation
    word_rate = 3.0  # 3 words per second
    f1_var = f1_base + 150 * np.sin(2 * np.pi * word_rate * t) + 50 * np.sin(2 * np.pi * word_rate * 2.3 * t)
    f2_var = f2_base + 300 * np.sin(2 * np.pi * word_rate * 0.7 * t) + 100 * np.sin(2 * np.pi * word_rate * 1.1 * t)
    
    # Create speech-like signal with multiple harmonics
    signal = (
        0.6 * np.sin(2 * np.pi * f1_var * t) +
        0.4 * np.sin(2 * np.pi * f2_var * t) + 
        0.3 * np.sin(2 * np.pi * f3_base * t) +
        0.2 * np.sin(2 * np.pi * f1_var * 2 * t)  # Second harmonic
    )
    
    # Add speech-like amplitude envelope with pauses
    word_envelope = np.ones_like(t)
    for i in range(int(word_rate * duration_seconds)):
        # Add brief pauses between "words"
        start_pause = (i + 0.8) / word_rate
        end_pause = (i + 0.95) / word_rate
        if start_pause < duration_seconds:
            pause_mask = (t >= start_pause) & (t <= min(end_pause, duration_seconds))
            word_envelope[pause_mask] *= 0.1  # Reduce volume during pauses
    
    # Apply overall speech envelope
    signal *= word_envelope
    
    # Add some realistic noise and breath sounds
    noise = 0.02 * np.random.normal(0, 1, len(signal))
    signal += noise
    
    # Convert to int16 PCM with proper scaling
    signal = np.clip(signal * 12000, -32767, 32767).astype(np.int16)
    return signal

async def test_live_client_fixes():
    """Test that our client fixes now work with loaded models"""
    uri = "ws://localhost:8000/voice?token=dev_token_12345&profile=cpu"
    
    try:
        logger.info("🔗 Testing live client fixes with loaded models...")
        async with websockets.connect(uri) as websocket:
            logger.info("✅ Connected")
            
            # Send corrected handshake
            start_msg = {
                "type": "start",
                "enable_asr": True,
                "enable_ser": True,
                "interim": True,
                "sampleRate": 16000
            }
            await websocket.send(json.dumps(start_msg))
            logger.info("📤 Sent corrected handshake")
            
            # Wait for handshake_ack
            handshake_response = await websocket.recv()
            handshake_data = json.loads(handshake_response)
            logger.info(f"🤝 Received: {handshake_data.get('type')} - Features: {handshake_data.get('features_enabled')}")
            logger.info(f"🧠 Models ready: {handshake_data.get('models_ready')}")
            
            # Generate realistic speech-like audio
            speech_audio = generate_speech_like_audio("Hello world, this is a test of speech recognition", duration_seconds=4.0)
            logger.info(f"🎵 Generated {len(speech_audio)} samples ({len(speech_audio)/16000:.1f}s) of speech-like audio")
            
            # Split into 30ms chunks (480 samples at 16kHz)
            chunk_size = 480
            chunks = [speech_audio[i:i+chunk_size] for i in range(0, len(speech_audio), chunk_size)]
            logger.info(f"📦 Split into {len(chunks)} chunks")
            
            responses_received = 0
            asr_events = 0
            ser_events = 0
            
            # Send chunks - no double encoding!
            for i, chunk in enumerate(chunks[:20]):  # Send first 20 chunks (600ms)
                pcm16_b64 = base64.b64encode(chunk.tobytes()).decode('ascii')
                
                # Create properly formatted audio chunk message
                audio_msg = {
                    "type": "audio_chunk",
                    "seq": i + 1,
                    "pcm16": pcm16_b64,  # Just base64, NOT double-encoded JSON!
                    "sampleRate": 16000,
                    "timeMs": int((i + 1) * 30)
                }
                
                logger.info(f"📤 Sending chunk {i+1} (samples={len(chunk)}, bytes={len(chunk.tobytes())})")
                await websocket.send(json.dumps(audio_msg))  # Single JSON encoding
                
                # Check for responses
                try:
                    response = await asyncio.wait_for(websocket.recv(), timeout=0.1)
                    response_data = json.loads(response)
                    responses_received += 1
                    
                    if response_data.get('type') in ['asr_partial', 'asr_interim']:
                        logger.info(f"🎙️ ASR Partial: '{response_data.get('text', '')}' (confidence: {response_data.get('confidence', 'N/A')})")
                        asr_events += 1
                    elif response_data.get('type') == 'asr_final':
                        logger.info(f"🎯 ASR Final: '{response_data.get('text', '')}' (confidence: {response_data.get('confidence', 'N/A')})")
                        asr_events += 1
                    elif response_data.get('type') in ['ser_result', 'ser']:
                        logger.info(f"😊 SER Result: {response_data.get('emotion', '')} (confidence: {response_data.get('confidence', 'N/A')})")
                        ser_events += 1
                    elif response_data.get('type') == 'error':
                        logger.error(f"❌ Error: {response_data.get('code')} - {response_data.get('message')}")
                    else:
                        logger.info(f"📨 Response: {response_data.get('type')}")
                        
                except asyncio.TimeoutError:
                    pass  # No immediate response
                
                await asyncio.sleep(0.03)  # 30ms delay between chunks
            
            # Wait longer for delayed ASR/SER processing
            logger.info("⏳ Waiting for final processing results...")
            for _ in range(50):  # Wait up to 5 seconds
                try:
                    response = await asyncio.wait_for(websocket.recv(), timeout=0.1)
                    response_data = json.loads(response)
                    responses_received += 1
                    
                    if response_data.get('type') in ['asr_partial', 'asr_interim']:
                        logger.info(f"🎙️ ASR Partial: '{response_data.get('text', '')}' (confidence: {response_data.get('confidence', 'N/A')})")
                        asr_events += 1
                    elif response_data.get('type') == 'asr_final':
                        logger.info(f"🎯 ASR Final: '{response_data.get('text', '')}' (confidence: {response_data.get('confidence', 'N/A')})")
                        asr_events += 1
                    elif response_data.get('type') in ['ser_result', 'ser']:
                        logger.info(f"😊 SER Result: {response_data.get('emotion', '')} (confidence: {response_data.get('confidence', 'N/A')})")
                        ser_events += 1
                    else:
                        logger.info(f"📨 Response: {response_data.get('type')}")
                        
                except asyncio.TimeoutError:
                    continue
            
            # Send EOS
            await websocket.send(json.dumps({"type": "eos"}))
            logger.info("📤 Sent EOS")
            
            # Get EOS response
            try:
                eos_response = await asyncio.wait_for(websocket.recv(), timeout=3.0)
                eos_data = json.loads(eos_response)
                logger.info(f"📊 Final Stats: {eos_data.get('stats', {})}")
                
                # Check if we got the events we expected
                server_asr = eos_data.get('stats', {}).get('asrEvents', 0)
                server_ser = eos_data.get('stats', {}).get('serEvents', 0)
                
                if server_asr > 0:
                    logger.info(f"✅ SUCCESS: ASR working! Received {server_asr} ASR events")
                else:
                    logger.warning(f"⚠️ No ASR events in server stats (client received {asr_events})")
                    
                if server_ser > 0:
                    logger.info(f"✅ SUCCESS: SER working! Received {server_ser} SER events")
                else:
                    logger.warning(f"⚠️ No SER events in server stats (client received {ser_events})")
                    
            except asyncio.TimeoutError:
                logger.warning("⏰ No EOS response received")
            
            logger.info(f"🎉 Test completed! Client received {responses_received} responses ({asr_events} ASR, {ser_events} SER)")
            
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")

if __name__ == "__main__":
    print("🎉 LIVE CLIENT FIXES TEST")
    print("=" * 80)
    print("Testing our client fixes with loaded models:")
    print("- Fixed handshake message format")
    print("- Added handshake_ack and eos handlers")
    print("- Verified PCM encoding (no double-encoding)")
    print("- Should now see live ASR transcripts and SER emotions!")
    print("=" * 80)
    
    asyncio.run(test_live_client_fixes())