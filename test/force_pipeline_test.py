#!/usr/bin/env python3
"""
Minimal script to force-load pipeline components and test basic functionality.
Run this to verify all models load correctly before WebSocket testing.
"""
import sys
import os
import asyncio
import logging
import numpy as np
from pathlib import Path

# Add src to Python path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))
os.chdir(str(Path(__file__).parent.parent))

# Configure debug logging
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

async def force_load_pipeline():
    """Force load all pipeline components and test basic functionality."""
    try:
        logger.info("🚀 FORCE LOADING pipeline components...")
        
        # Import components
        from pipeline.manager import VoicePipelineManager
        from models.messages import AudioChunk
        
        # Create pipeline with CPU profile
        logger.info("🔧 Creating pipeline manager...")
        pipeline = VoicePipelineManager("cpu")
        
        # Force initialization with detailed logging
        logger.info("🔧 Starting forced initialization...")
        await pipeline.initialize()
        
        # Verify initialization
        if not pipeline._is_initialized():
            logger.error("❌ Pipeline failed to initialize!")
            return False
            
        logger.info("✅ Pipeline initialization successful!")
        
        # Test with synthetic audio chunk
        logger.info("🎙️ Testing with synthetic audio...")
        
        # Generate 440Hz tone (2000 samples = 125ms at 16kHz)
        sample_rate = 16000
        samples = 2000
        t = np.linspace(0, samples / sample_rate, samples, False)
        audio_data = (np.sin(2 * np.pi * 440 * t) * 0.8 * 32767).astype(np.int16)
        
        # Create test chunk
        test_chunk = AudioChunk(
            data=audio_data.tobytes(),
            timestamp_ms=1000,
            sample_rate=sample_rate
        )
        
        logger.info(f"🎙️ Test chunk: {len(test_chunk.data)} bytes, {samples} samples")
        
        # Process test chunk
        logger.info("🎙️ Processing test chunk through pipeline...")
        message_count = 0
        
        try:
            async for message in pipeline.process_audio_chunk(test_chunk):
                message_count += 1
                logger.info(f"✅ Pipeline message {message_count}: {message.type}")
                
                if hasattr(message, 'text'):
                    logger.info(f"   ASR text: '{message.text}'")
                elif hasattr(message, 'emotion'):
                    logger.info(f"   Emotion: {message.emotion} (confidence: {message.confidence})")
                elif hasattr(message, 'audio'):
                    logger.info(f"   TTS audio: {len(message.audio)} chars")
                    
        except Exception as processing_error:
            logger.error(f"❌ Processing failed: {processing_error}")
            import traceback
            traceback.print_exc()
            
        logger.info(f"🎙️ Chunk processing complete - {message_count} messages")
        
        # Test EOS processing
        logger.info("🎯 Testing EOS processing...")
        eos_message_count = 0
        
        try:
            async for message in pipeline.process_end_of_speech():
                eos_message_count += 1
                logger.info(f"✅ EOS message {eos_message_count}: {message.type}")
                
        except Exception as eos_error:
            logger.error(f"❌ EOS processing failed: {eos_error}")
            import traceback
            traceback.print_exc()
            
        logger.info(f"🎯 EOS processing complete - {eos_message_count} messages")
        
        # Print pipeline stats
        stats = pipeline.get_pipeline_stats()
        logger.info(f"📊 Pipeline stats: {stats}")
        
        logger.info("🎉 FORCE LOAD TEST COMPLETE!")
        return True
        
    except Exception as e:
        logger.error(f"❌ Force load test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

async def main():
    logger.info("🔧 Starting force pipeline test...")
    
    try:
        success = await asyncio.wait_for(force_load_pipeline(), timeout=120.0)
        if success:
            logger.info("✅ Force load test PASSED")
            return 0
        else:
            logger.error("❌ Force load test FAILED")
            return 1
            
    except asyncio.TimeoutError:
        logger.error("❌ Force load test TIMED OUT")
        return 1
    except Exception as e:
        logger.error(f"❌ Test error: {e}")
        return 1

if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)