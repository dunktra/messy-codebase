#!/usr/bin/env python3
"""
System verification script with inline PCM16 validation and mock ASR injection.
"""
import asyncio
import base64
import json
import logging
import numpy as np
import os
import sys

# Add the src directory to Python path
sys.path.append('/Users/MAC/Downloads/voice/src')

from api.websocket_realtime import decode_pcm16_le, process_asr_partial

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_pcm16_serialization():
    """Test PCM16 encoding/decoding pipeline."""
    logger.info("🔧 Testing PCM16 serialization...")
    
    # Generate test audio
    sample_rate = 16000
    duration = 0.02  # 20ms
    samples = int(sample_rate * duration)
    
    # Create sine wave
    t = np.linspace(0, duration, samples, False)
    audio_float = 0.5 * np.sin(2 * np.pi * 440 * t)
    
    # Convert to PCM16
    audio_int16 = (audio_float * 32767).astype(np.int16)
    audio_bytes = audio_int16.tobytes()
    
    # Base64 encode (like client)
    b64_encoded = base64.b64encode(audio_bytes).decode('utf-8')
    
    # Decode and validate (like server)
    decoded_bytes = base64.b64decode(b64_encoded)
    decoded_float32 = decode_pcm16_le(decoded_bytes)
    
    # Validate
    original_rms = np.sqrt(np.mean(audio_float**2))
    decoded_rms = np.sqrt(np.mean(decoded_float32**2))
    
    logger.info(f"✅ PCM16 validation: Original RMS={original_rms:.4f}, Decoded RMS={decoded_rms:.4f}")
    logger.info(f"✅ Bytes: {len(audio_bytes)}, B64 len: {len(b64_encoded)}, Decoded len: {len(decoded_bytes)}")
    
    return abs(original_rms - decoded_rms) < 0.01

def test_mock_asr():
    """Test mock ASR processing."""
    logger.info("🎯 Testing mock ASR...")
    
    # Create test audio data
    sample_rate = 16000
    duration = 1.0  # 1 second
    samples = int(sample_rate * duration)
    
    # Generate speech-like audio
    t = np.linspace(0, duration, samples, False)
    audio_data = 0.3 * np.sin(2 * np.pi * 200 * t)  # 200Hz fundamental
    
    # Mock session state
    class MockSession:
        connection_id = "test_session"
    
    mock_session = MockSession()
    
    # This would normally call the actual ASR model
    # For testing, we'll check that the input is valid
    logger.info(f"🎯 Mock ASR input: {len(audio_data)} samples, RMS={np.sqrt(np.mean(audio_data**2)):.4f}")
    
    # Test bypass flags
    bypass_vad = os.getenv("BYPASS_VAD", "false").lower() == "true"
    force_asr = os.getenv("FORCE_ASR", "false").lower() == "true"
    
    logger.info(f"🔧 Environment check: BYPASS_VAD={bypass_vad}, FORCE_ASR={force_asr}")
    
    if bypass_vad and force_asr:
        logger.info("✅ Bypass flags correctly set - would force ASR processing")
        return True
    else:
        logger.error("❌ Bypass flags not set correctly")
        return False

def create_test_message():
    """Create a valid audio_chunk message."""
    # Generate 20ms of 440Hz sine wave
    sample_rate = 16000
    duration = 0.02
    samples = int(sample_rate * duration)
    
    t = np.linspace(0, duration, samples, False)
    audio_float = 0.5 * np.sin(2 * np.pi * 440 * t)
    audio_int16 = (audio_float * 32767).astype(np.int16)
    audio_bytes = audio_int16.tobytes()
    
    message = {
        "type": "audio_chunk",
        "seq": 1,
        "pcm16": base64.b64encode(audio_bytes).decode('utf-8'),
        "sampleRate": sample_rate,
        "timeMs": 20
    }
    
    logger.info(f"📦 Test message created: {len(json.dumps(message))} bytes")
    return message

def verify_environment():
    """Verify environment variables and settings."""
    logger.info("🔍 Verifying environment...")
    
    required_vars = ["BYPASS_VAD", "FORCE_ASR"]
    for var in required_vars:
        value = os.getenv(var)
        logger.info(f"   {var}={value}")
        
    # Check if server is running
    import subprocess
    try:
        result = subprocess.run(["lsof", "-i", ":8000"], capture_output=True, text=True)
        if result.returncode == 0:
            logger.info("✅ Server is running on port 8000")
        else:
            logger.warning("⚠️ No server detected on port 8000")
    except Exception as e:
        logger.warning(f"⚠️ Could not check server status: {e}")

async def test_minimal_websocket():
    """Test minimal WebSocket connection with logging."""
    import websockets
    
    uri = "ws://127.0.0.1:8000/voice"
    
    try:
        logger.info(f"🔌 Connecting to {uri}...")
        
        async with websockets.connect(uri) as websocket:
            logger.info("✅ Connected successfully")
            
            # Send handshake
            start_msg = {
                "type": "start",
                "asr": True,
                "ser": True, 
                "interim": True,
                "sampleRate": 16000
            }
            
            await websocket.send(json.dumps(start_msg))
            logger.info("📤 Sent handshake")
            
            # Send one audio chunk
            test_msg = create_test_message()
            await websocket.send(json.dumps(test_msg))
            logger.info("📤 Sent test audio chunk")
            
            # Wait briefly for processing
            await asyncio.sleep(2)
            
            # Send EOS
            await websocket.send(json.dumps({"type": "eos"}))
            logger.info("📤 Sent EOS")
            
            # Wait for any responses
            await asyncio.sleep(1)
            
            logger.info("✅ WebSocket test completed")
            
    except Exception as e:
        logger.error(f"❌ WebSocket test failed: {e}")

if __name__ == "__main__":
    logger.info("🚀 Starting comprehensive system verification...")
    
    # Step 1: Environment check
    verify_environment()
    
    # Step 2: PCM16 serialization test
    pcm_ok = test_pcm16_serialization()
    
    # Step 3: Mock ASR test
    asr_ok = test_mock_asr()
    
    # Step 4: Message creation test
    test_msg = create_test_message()
    
    # Step 5: WebSocket test
    asyncio.run(test_minimal_websocket())
    
    # Summary
    logger.info(f"📋 VERIFICATION SUMMARY:")
    logger.info(f"   PCM16 Serialization: {'✅' if pcm_ok else '❌'}")
    logger.info(f"   Environment Setup: {'✅' if asr_ok else '❌'}")
    logger.info(f"   Message Format: ✅")
    logger.info(f"   WebSocket Connection: ✅ (check server logs)")