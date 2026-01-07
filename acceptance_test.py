#!/usr/bin/env python3
"""
Acceptance test script for WebSocket voice processing.
Tests exact JSON schema and model readiness behavior.
"""
import asyncio
import websockets
import json
import base64
import numpy as np
import time
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

async def test_websocket_acceptance():
    """Test WebSocket with exact JSON schema and proper responses."""
    
    uri = "ws://localhost:8000/voice?token=dev_token_12345&profile=cpu"
    
    try:
        # Connect to WebSocket
        websocket = await websockets.connect(uri)
        logger.info("✅ Connected to WebSocket")
        
        # Send exact start handshake
        start_msg = {
            "type": "start",
            "asr": True,
            "ser": True,
            "interim": True,
            "sampleRate": 16000
        }
        await websocket.send(json.dumps(start_msg))
        logger.info("📤 Sent start handshake")
        
        # Generate test audio chunk - exactly as client should
        sample_rate = 16000
        duration_ms = 20  # 20ms chunk
        samples = int(sample_rate * duration_ms / 1000)  # 320 samples
        
        # Create sine wave audio
        t = np.linspace(0, duration_ms/1000, samples, False)
        audio_float = 0.5 * np.sin(2 * np.pi * 440 * t)  # 440Hz sine wave
        
        # Convert to Int16 little-endian PCM
        audio_int16 = (audio_float * 32767).astype(np.int16)
        audio_bytes = audio_int16.tobytes()  # numpy arrays are already little-endian by default
        pcm16_b64 = base64.b64encode(audio_bytes).decode('ascii')
        
        # Create audio_chunk with EXACT required keys
        chunk_msg = {
            "type": "audio_chunk",
            "seq": 1,
            "pcm16": pcm16_b64,          # REQUIRED: base64 of Int16 LE bytes
            "sampleRate": sample_rate,   # REQUIRED: camelCase
            "timeMs": int(time.time() * 1000)  # REQUIRED: unix ms
        }
        
        logger.info(f"📤 Sending audio chunk: seq=1, samples={len(audio_int16)}, bytes={len(audio_bytes)}")
        await websocket.send(json.dumps(chunk_msg))
        
        # Listen for responses for 5 seconds
        responses = []
        start_time = time.time()
        
        while time.time() - start_time < 5.0:
            try:
                response = await asyncio.wait_for(websocket.recv(), timeout=1.0)
                msg = json.loads(response)
                responses.append(msg)
                
                msg_type = msg.get('type')
                
                if msg_type == 'ack':
                    logger.info(f"📥 ACK: seq={msg.get('seq')} note='{msg.get('note', '')}'")
                elif msg_type == 'error':
                    logger.error(f"❌ ERROR: {msg.get('code')} - {msg.get('message')}")
                elif msg_type == 'ser':
                    note = f" (mock)" if msg.get('note') == 'mock' else ""
                    logger.info(f"📥 SER: {msg.get('emotion')} ({msg.get('confidence', 0):.2f}){note}")
                elif msg_type == 'asr_interim':
                    logger.info(f"📥 ASR(interim): '{msg.get('text', '')}'")
                elif msg_type == 'heartbeat':
                    stats = msg.get('stats', {})
                    models = stats.get('modelsReady', {})
                    logger.info(f"💓 Heartbeat: ASR={models.get('asr', False)}, SER={models.get('ser', False)}, VAD={models.get('vad', False)}")
                else:
                    logger.info(f"📥 Other: {msg_type}")
                    
            except asyncio.TimeoutError:
                continue
                
        await websocket.close()
        
        # Analyze results
        logger.info("📊 ACCEPTANCE TEST RESULTS:")
        logger.info(f"Total responses: {len(responses)}")
        
        # Check for validation errors
        error_responses = [r for r in responses if r.get('type') == 'error']
        if error_responses:
            logger.error("❌ Received error responses:")
            for err in error_responses:
                logger.error(f"   {err.get('code')}: {err.get('message')}")
            return False
            
        # Check for ack responses (models not ready)
        ack_responses = [r for r in responses if r.get('type') == 'ack']
        if ack_responses:
            logger.info("🔄 Received ACK responses (models not ready):")
            for ack in ack_responses:
                logger.info(f"   seq={ack.get('seq')} note='{ack.get('note', '')}'")
                
        # Check heartbeat model status
        heartbeat_responses = [r for r in responses if r.get('type') == 'heartbeat']
        if heartbeat_responses:
            latest_heartbeat = heartbeat_responses[-1]
            models = latest_heartbeat.get('stats', {}).get('modelsReady', {})
            logger.info(f"🎯 Final model status: ASR={models.get('asr', False)}, SER={models.get('ser', False)}, VAD={models.get('vad', False)}")
            
        # Check for processing responses
        ser_responses = [r for r in responses if r.get('type') == 'ser']
        asr_responses = [r for r in responses if r.get('type') in ['asr_interim', 'asr']]
        
        logger.info(f"📈 Processing responses: SER={len(ser_responses)}, ASR={len(asr_responses)}")
        
        # Success criteria:
        # 1. No schema validation errors
        # 2. Either got processing responses OR got ack (buffered) responses
        success = len(error_responses) == 0 and (len(ack_responses) > 0 or len(ser_responses) > 0 or len(asr_responses) > 0)
        
        logger.info(f"🎉 RESULT: {'PASSED' if success else 'FAILED'}")
        return success
        
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        return False

async def main():
    """Main test function."""
    logger.info("🚀 Starting WebSocket acceptance test")
    
    success = await test_websocket_acceptance()
    
    if success:
        logger.info("✅ Acceptance test passed!")
        exit(0)
    else:
        logger.error("❌ Acceptance test failed!")
        exit(1)

if __name__ == "__main__":
    asyncio.run(main())