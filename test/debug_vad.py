#!/usr/bin/env python3
"""
Debug script to test VAD model initialization separately.
"""
import logging
import sys
import os
from pathlib import Path

# Add src to Python path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

# Configure logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

async def test_vad_initialization():
    """Test VAD model initialization to identify issues."""
    try:
        logger.info("Testing VAD model initialization...")
        
        # Import VAD components
        from pipeline.vad import VoiceActivityDetector, VADConfig
        from models.messages import AudioChunk
        import numpy as np
        import time
        
        # Create VAD config with silero-vad 5.1.2 recommended threshold
        vad_config = VADConfig(threshold=0.5)
        logger.info(f"VAD config: threshold={vad_config.threshold}")
        
        # Initialize VAD
        vad = VoiceActivityDetector(vad_config)
        logger.info("VAD detector created, initializing model...")
        
        await vad.initialize()
        logger.info("✅ VAD model initialization successful")
        
        # Test with dummy audio
        logger.info("Testing VAD with dummy audio...")
        
        # Generate test audio (silence)
        sample_rate = 16000
        duration_ms = 300  # 300ms chunk
        samples = int(sample_rate * duration_ms / 1000)
        
        # Test with silence
        silence_data = np.zeros(samples, dtype=np.int16).tobytes()
        silence_chunk = AudioChunk(
            data=silence_data,
            timestamp_ms=int(time.time() * 1000),
            sample_rate=sample_rate
        )
        
        vad_result = vad.detect_speech(silence_chunk)
        logger.info(f"VAD result for silence: is_speech={vad_result.is_speech}, confidence={vad_result.confidence:.3f}")
        
        # Test with tone
        t = np.linspace(0, duration_ms / 1000, samples, False)
        tone_data = (np.sin(2 * np.pi * 440 * t) * 16000).astype(np.int16).tobytes()
        tone_chunk = AudioChunk(
            data=tone_data,
            timestamp_ms=int(time.time() * 1000),
            sample_rate=sample_rate
        )
        
        vad_result = vad.detect_speech(tone_chunk)
        logger.info(f"VAD result for tone: is_speech={vad_result.is_speech}, confidence={vad_result.confidence:.3f}")
        
        logger.info("✅ VAD testing complete")
        return True
        
    except Exception as e:
        logger.error(f"❌ VAD testing failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

if __name__ == "__main__":
    import asyncio
    success = asyncio.run(test_vad_initialization())
    sys.exit(0 if success else 1)