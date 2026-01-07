#!/usr/bin/env python3
"""
Test pipeline components individually to find the bottleneck.
"""
import sys
import os
import asyncio
import logging
from pathlib import Path

# Add src to Python path  
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

async def test_pipeline_components():
    """Test each pipeline component initialization individually."""
    
    # Test config loading
    try:
        logger.info("🔧 Testing config manager...")
        from config.manager import get_config_manager
        config_manager = get_config_manager()
        profile_config = config_manager.get_profile("cpu")
        logger.info(f"✅ Config loaded: {profile_config['vad']}")
    except Exception as e:
        logger.error(f"❌ Config manager failed: {e}")
        return False
    
    # Test VAD
    try:
        logger.info("🔧 Testing VAD initialization...")
        # Import components with absolute imports
        sys.path.append(str(Path(__file__).parent.parent / "src"))
        os.chdir(str(Path(__file__).parent.parent))
        
        from pipeline.vad import VoiceActivityDetector, VADConfig
        vad_config = VADConfig(threshold=0.1)
        vad = VoiceActivityDetector(vad_config)
        
        logger.info("🔧 VAD created, initializing model...")
        await vad.initialize()
        logger.info("✅ VAD initialization successful")
    except Exception as e:
        logger.error(f"❌ VAD initialization failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test ASR
    try:
        logger.info("🔧 Testing ASR initialization...")
        from pipeline.asr import AutomaticSpeechRecognizer, ASRConfig
        
        asr_config = ASRConfig(model_size="tiny", device="cpu", compute_type="int8")  # Use tiny model for faster init
        asr = AutomaticSpeechRecognizer(asr_config)
        
        logger.info("🔧 ASR created, initializing model (this may take time)...")
        await asr.initialize()
        logger.info("✅ ASR initialization successful")
    except Exception as e:
        logger.error(f"❌ ASR initialization failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test SER
    try:
        logger.info("🔧 Testing SER initialization...")
        from pipeline.ser import SpeechEmotionRecognizer, SERConfig
        
        ser_config = SERConfig(device="cpu")
        ser = SpeechEmotionRecognizer(ser_config)
        
        logger.info("🔧 SER created, initializing model...")
        await ser.initialize()
        logger.info("✅ SER initialization successful")
    except Exception as e:
        logger.error(f"❌ SER initialization failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test TTS
    try:
        logger.info("🔧 Testing TTS initialization...")
        from pipeline.tts import TextToSpeechSynthesizer, TTSConfig
        
        tts_config = TTSConfig(device="cpu", use_gpu=False)
        tts = TextToSpeechSynthesizer(tts_config)
        
        logger.info("🔧 TTS created, initializing model...")
        await tts.initialize()
        logger.info("✅ TTS initialization successful")
    except Exception as e:
        logger.error(f"❌ TTS initialization failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    logger.info("🎉 All pipeline components initialized successfully!")
    return True

if __name__ == "__main__":
    success = asyncio.run(test_pipeline_components())
    sys.exit(0 if success else 1)