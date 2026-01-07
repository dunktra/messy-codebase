#!/usr/bin/env python3
"""
Test pipeline manager initialization exactly as WebSocket does.
"""
import sys
import os
import asyncio
import logging
from pathlib import Path

# Set up environment like dev server
os.environ.update({
    "VOICE_SERVICE_HOST": "127.0.0.1",
    "VOICE_SERVICE_PORT": "8000", 
    "VOICE_SERVICE_DEBUG": "true",
    "BEARER_TOKEN": "default_dev_token",
    "PROFILE": "auto",
    "LOG_LEVEL": "DEBUG"
})

# Add src to Python path  
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))
os.chdir(str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

async def test_pipeline_manager_init():
    """Test pipeline manager initialization with detailed logging."""
    
    try:
        logger.info("🔧 Testing VoicePipelineManager initialization...")
        
        from pipeline.manager import VoicePipelineManager
        from config.manager import get_config_manager
        
        # Auto-detect optimal profile (like WebSocket handler does)
        config_manager = get_config_manager()
        profile = config_manager.detect_optimal_profile()
        logger.info(f"🔧 Detected profile: {profile}")
        
        # Create pipeline manager
        logger.info("🔧 Creating VoicePipelineManager...")
        pipeline = VoicePipelineManager(profile)
        logger.info("🔧 Pipeline manager created")
        
        # Initialize (this is where it might hang)
        logger.info("🔧 Starting pipeline initialization...")
        start_time = asyncio.get_event_loop().time()
        
        await pipeline.initialize()
        
        end_time = asyncio.get_event_loop().time()
        logger.info(f"✅ Pipeline initialization completed in {end_time - start_time:.2f}s")
        
        # Test if components are initialized
        logger.info(f"🔧 Pipeline initialized: {pipeline._is_initialized()}")
        logger.info(f"🔧 VAD initialized: {pipeline.vad is not None}")
        logger.info(f"🔧 ASR initialized: {pipeline.asr is not None}")
        logger.info(f"🔧 SER initialized: {pipeline.ser is not None}")
        logger.info(f"🔧 TTS initialized: {pipeline.tts is not None}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Pipeline initialization failed: {e}")
        import traceback
        traceback.print_exc()
        return False

async def main():
    logger.info("🚀 Starting pipeline initialization test...")
    
    # Set timeout to detect hangs
    try:
        success = await asyncio.wait_for(test_pipeline_manager_init(), timeout=30.0)
        if success:
            logger.info("🎉 Pipeline initialization test PASSED")
        else:
            logger.error("❌ Pipeline initialization test FAILED")
            
    except asyncio.TimeoutError:
        logger.error("❌ Pipeline initialization test TIMED OUT (30s)")
        return False
    except Exception as e:
        logger.error(f"❌ Test failed with exception: {e}")
        return False
        
    return success

if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)