#!/usr/bin/env python3
"""
Simple WebSocket test snippet to verify ASR/SER responses.
Sends longer audio chunks to ensure ASR generates results.
"""
import asyncio
import json
import base64
import numpy as np
import websockets
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def generate_long_speech_audio() -> str:
    """Generate longer speech-like audio (1 second, more realistic)."""
    sample_rate = 16000
    duration = 1.0  # 1 second
    samples = int(sample_rate * duration)
    
    # Generate more speech-like signal with multiple frequencies
    t = np.linspace(0, duration, samples, False)
    
    # Mix of formants like real speech
    audio = (
        0.4 * np.sin(2 * np.pi * 200 * t) +      # F1 (fundamental)
        0.3 * np.sin(2 * np.pi * 600 * t) +      # F2 
        0.2 * np.sin(2 * np.pi * 1200 * t) +     # F3
        0.1 * np.sin(2 * np.pi * 2400 * t)       # F4
    )
    
    # Add amplitude modulation to simulate speech rhythm
    envelope = 0.8 + 0.2 * np.sin(2 * np.pi * 5 * t)  # 5 Hz modulation
    audio *= envelope
    
    # Convert to PCM16
    audio_int16 = (audio * 16000).astype(np.int16)  # Scale for good amplitude
    return base64.b64encode(audio_int16.tobytes()).decode()

async def test_websocket_responses():
    """Test WebSocket with longer audio to get ASR responses."""
    try:
        uri = "ws://localhost:8000/voice?token=default_dev_token&profile=cpu"
        
        async with websockets.connect(uri, ping_interval=60, ping_timeout=30) as websocket:
            logger.info("✅ Connected to WebSocket")
            
            # Generate longer audio chunk
            audio_b64 = generate_long_speech_audio()
            logger.info(f"🎵 Generated speech audio: {len(audio_b64)} chars")
            
            # Send the audio chunk
            chunk_msg = {
                "type": "chunk",
                "pcm16": audio_b64,
                "sampleRate": 16000,
                "timeMs": int(1000 * 1000)  # timestamp
            }
            
            logger.info("📤 Sending audio chunk...")
            await websocket.send(json.dumps(chunk_msg))
            
            # Wait a moment for processing
            await asyncio.sleep(3)
            
            # Send EOS
            eos_msg = {"type": "eos"}
            logger.info("📤 Sending EOS...")
            await websocket.send(json.dumps(eos_msg))
            
            # Collect responses
            responses = []
            
            try:
                for i in range(5):  # Wait for up to 5 responses
                    response = await asyncio.wait_for(websocket.recv(), timeout=120.0)
                    response_data = json.loads(response)
                    responses.append(response_data)
                    
                    msg_type = response_data.get('type')
                    logger.info(f"📥 Response {i+1}: {msg_type}")
                    
                    if msg_type == 'asr':
                        text = response_data.get('text', '')
                        partial = response_data.get('partial', False)
                        logger.info(f"  ✅ ASR: '{text}' (partial={partial})")
                    elif msg_type == 'ser':
                        emotion = response_data.get('emotion', '')
                        confidence = response_data.get('confidence', 0)
                        logger.info(f"  ✅ SER: {emotion} (confidence={confidence})")
                    elif msg_type == 'tts':
                        audio_len = len(response_data.get('audio', ''))
                        logger.info(f"  ✅ TTS: {audio_len} chars audio")
                    elif msg_type == 'error':
                        logger.error(f"  ❌ Error: {response_data.get('message', '')}")
                        
            except asyncio.TimeoutError:
                logger.info("⏰ Response timeout")
            
            # Summary
            asr_count = len([r for r in responses if r.get('type') == 'asr'])
            ser_count = len([r for r in responses if r.get('type') == 'ser'])
            
            logger.info(f"📊 Results: {len(responses)} total, {asr_count} ASR, {ser_count} SER")
            
            if asr_count >= 1 and ser_count >= 1:
                logger.info("🎉 SUCCESS: Got both ASR and SER responses!")
                return True
            else:
                logger.warning(f"⚠️ Incomplete: ASR={asr_count}, SER={ser_count}")
                return False
                
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        return False

if __name__ == "__main__":
    success = asyncio.run(test_websocket_responses())
    logger.info(f"Result: {'✅ PASS' if success else '❌ FAIL'}")
    exit(0 if success else 1)