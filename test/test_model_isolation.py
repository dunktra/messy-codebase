#!/usr/bin/env python3
"""
Test individual model loading to isolate which one hangs.
"""
import asyncio
import logging
import time
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

async def test_vad_loading():
    """Test VAD model loading in isolation."""
    try:
        logger.info("🔧 Testing VAD model loading...")
        start_time = time.time()
        
        from src.pipeline.vad import VoiceActivityDetector, VADConfig
        
        config = VADConfig(
            threshold=0.01,
            min_speech_duration_ms=250,
            min_silence_duration_ms=100,
            sample_rate=16000
        )
        
        vad = VoiceActivityDetector(config)
        await asyncio.wait_for(vad.initialize(), timeout=30.0)
        
        load_time = time.time() - start_time
        logger.info(f"✅ VAD loaded successfully in {load_time:.2f}s")
        return True
        
    except asyncio.TimeoutError:
        logger.error("❌ VAD loading timed out after 30s")
        return False
    except Exception as e:
        logger.error(f"❌ VAD loading failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

async def test_asr_loading():
    """Test ASR model loading in isolation."""
    try:
        logger.info("🔧 Testing ASR model loading...")
        start_time = time.time()
        
        from src.pipeline.asr import AutomaticSpeechRecognizer, ASRConfig
        
        config = ASRConfig(
            model_size="tiny",
            device="cpu",
            compute_type="int8",
            sample_rate=16000
        )
        
        asr = AutomaticSpeechRecognizer(config)
        await asyncio.wait_for(asr.initialize(), timeout=30.0)
        
        load_time = time.time() - start_time
        logger.info(f"✅ ASR loaded successfully in {load_time:.2f}s")
        return True
        
    except asyncio.TimeoutError:
        logger.error("❌ ASR loading timed out after 30s")
        return False
    except Exception as e:
        logger.error(f"❌ ASR loading failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

async def test_ser_loading():
    """Test SER model loading in isolation."""
    try:
        logger.info("🔧 Testing SER model loading...")
        start_time = time.time()
        
        from src.pipeline.ser import SpeechEmotionRecognizer, SERConfig
        
        config = SERConfig(
            model_name="speechbrain/emotion-recognition-wav2vec2-IEMOCAP",
            confidence_threshold=0.55,
            device="cpu",
            sample_rate=16000
        )
        
        ser = SpeechEmotionRecognizer(config)
        await asyncio.wait_for(ser.initialize(), timeout=30.0)
        
        load_time = time.time() - start_time
        logger.info(f"✅ SER loaded successfully in {load_time:.2f}s")
        return True
        
    except asyncio.TimeoutError:
        logger.error("❌ SER loading timed out after 30s")
        return False
    except Exception as e:
        logger.error(f"❌ SER loading failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

async def test_tts_loading():
    """Test TTS model loading in isolation."""
    try:
        logger.info("🔧 Testing TTS model loading...")
        start_time = time.time()
        
        from src.pipeline.tts import TextToSpeechSynthesizer, TTSConfig
        
        config = TTSConfig(
            device="cpu",
            use_gpu=False,
            sample_rate=16000
        )
        
        tts = TextToSpeechSynthesizer(config)
        await asyncio.wait_for(tts.initialize(), timeout=30.0)
        
        load_time = time.time() - start_time
        logger.info(f"✅ TTS loaded successfully in {load_time:.2f}s")
        return True
        
    except asyncio.TimeoutError:
        logger.error("❌ TTS loading timed out after 30s")
        return False
    except Exception as e:
        logger.error(f"❌ TTS loading failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

async def main():
    """Test all models individually."""
    logger.info("🚀 Starting individual model loading tests...")
    
    results = {}
    
    # Test each model individually
    tests = [
        ("VAD", test_vad_loading),
        ("ASR", test_asr_loading),
        ("SER", test_ser_loading),
        ("TTS", test_tts_loading)
    ]
    
    for model_name, test_func in tests:
        logger.info(f"\n{'='*50}")
        logger.info(f"Testing {model_name} model...")
        logger.info(f"{'='*50}")
        
        try:
            result = await test_func()
            results[model_name] = result
            
            if result:
                logger.info(f"✅ {model_name} test PASSED")
            else:
                logger.error(f"❌ {model_name} test FAILED")
                
        except Exception as e:
            logger.error(f"❌ {model_name} test crashed: {e}")
            results[model_name] = False
            
        # Small delay between tests
        await asyncio.sleep(1)
    
    # Summary
    logger.info(f"\n{'='*50}")
    logger.info("SUMMARY:")
    logger.info(f"{'='*50}")
    
    for model_name, success in results.items():
        status = "✅ PASS" if success else "❌ FAIL"
        logger.info(f"{model_name:>4}: {status}")
    
    total_passed = sum(results.values())
    total_tests = len(results)
    
    logger.info(f"\nOverall: {total_passed}/{total_tests} tests passed")
    
    if total_passed == total_tests:
        logger.info("🎉 All models load successfully!")
        return True
    else:
        failed_models = [name for name, result in results.items() if not result]
        logger.error(f"❌ Failed models: {', '.join(failed_models)}")
        return False

if __name__ == "__main__":
    success = asyncio.run(main())
    exit(0 if success else 1)