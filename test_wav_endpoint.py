#!/usr/bin/env python3
"""
Test endpoint for uploading WAV files and testing ASR/SER pipeline directly.
This allows debugging the server models without WebSocket complexity.
"""
import os
import tempfile
import uuid
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import numpy as np
import logging
import asyncio
import time

# Import the processing functions from our main server
try:
    from src.api.websocket_realtime import (
        process_asr_batch, process_ser, _models_ready, 
        _asr_model, _ser_model, decode_pcm16_le, safe_concatenate
    )
except ImportError as e:
    print(f"Warning: Could not import processing functions: {e}")

logger = logging.getLogger(__name__)

app = FastAPI(title="Voice Processing Test Endpoints", version="1.0.0")

@app.post("/test/upload_wav")
async def test_upload_wav(wav_file: UploadFile = File(...)):
    """
    Upload a WAV file and run it through the ASR + SER pipeline.
    Returns results or errors for debugging.
    """
    try:
        # Validate file type
        if not wav_file.filename.lower().endswith(('.wav', '.wave')):
            raise HTTPException(status_code=400, detail="File must be a WAV file")
        
        # Save uploaded file temporarily
        temp_path = os.path.join(tempfile.gettempdir(), f"test_{uuid.uuid4().hex[:8]}.wav")
        
        with open(temp_path, 'wb') as f:
            content = await wav_file.read()
            f.write(content)
        
        logger.info(f"📁 Saved uploaded WAV to {temp_path} ({len(content)} bytes)")
        
        # Load and process the audio file
        try:
            import soundfile as sf
            
            # Read audio file
            audio_data, sample_rate = sf.read(temp_path, dtype='float32')
            logger.info(f"🎵 Loaded audio: {len(audio_data)} samples @ {sample_rate}Hz")
            
            # Resample to 16kHz if needed
            if sample_rate != 16000:
                try:
                    import scipy.signal
                    audio_data = scipy.signal.resample(
                        audio_data, 
                        int(len(audio_data) * 16000 / sample_rate)
                    ).astype(np.float32)
                    sample_rate = 16000
                    logger.info(f"🔄 Resampled to 16kHz: {len(audio_data)} samples")
                except ImportError:
                    logger.warning("⚠️ scipy not available for resampling, using original rate")
            
            # Convert to mono if stereo
            if audio_data.ndim > 1:
                audio_data = np.mean(audio_data, axis=1)
                logger.info("🔄 Converted stereo to mono")
            
            # Compute audio statistics
            duration_s = len(audio_data) / sample_rate
            rms = np.sqrt(np.mean(audio_data**2))
            max_amp = np.max(np.abs(audio_data))
            nonzero_ratio = np.count_nonzero(audio_data) / len(audio_data)
            
            audio_stats = {
                "samples": len(audio_data),
                "duration_seconds": duration_s,
                "sample_rate": sample_rate,
                "rms": float(rms),
                "max_amplitude": float(max_amp),
                "nonzero_ratio": float(nonzero_ratio),
                "is_silence": rms < 1e-5 or nonzero_ratio < 0.01
            }
            
            logger.info(f"📊 Audio stats: {audio_stats}")
            
            results = {
                "filename": wav_file.filename,
                "temp_path": temp_path,
                "audio_stats": audio_stats,
                "models_ready": _models_ready,
                "asr_result": None,
                "ser_result": None,
                "errors": []
            }
            
            # Test ASR if model is ready and audio is sufficient
            if _models_ready.get("asr", False) and _asr_model is not None:
                try:
                    if len(audio_data) >= 800:  # Minimum samples for ASR
                        logger.info("🎙️ Running ASR test...")
                        
                        # Create mock session and websocket for compatibility
                        from dataclasses import dataclass
                        from typing import Any
                        
                        @dataclass
                        class MockSession:
                            connection_id: str = "test"
                            asr_errors: int = 0
                            asr_success: int = 0
                            
                        mock_session = MockSession()
                        
                        # Run ASR (this will handle its own error catching and audio debugging)
                        # We'll call the internal transcribe function directly
                        def transcribe_test():
                            result = _asr_model["model"].transcribe(
                                audio_data,
                                language="en", 
                                task="transcribe",
                                temperature=0.0,
                                beam_size=5,
                                verbose=False
                            )
                            
                            text = result.get("text", "").strip()
                            segments = result.get("segments", [])
                            
                            if segments:
                                confidences = [seg.get("avg_logprob", 0.0) for seg in segments]
                                avg_confidence = np.exp(np.mean(confidences)) if confidences else 0.0
                            else:
                                avg_confidence = 0.0
                            
                            return {
                                "text": text,
                                "confidence": float(avg_confidence),
                                "segments": segments
                            }
                        
                        asr_result = await asyncio.get_event_loop().run_in_executor(None, transcribe_test)
                        results["asr_result"] = asr_result
                        logger.info(f"✅ ASR result: '{asr_result['text']}' (conf={asr_result['confidence']:.3f})")
                        
                    else:
                        results["errors"].append(f"Audio too short for ASR: {len(audio_data)} samples < 800")
                        
                except Exception as asr_error:
                    error_msg = f"ASR test failed: {asr_error}"
                    logger.error(f"❌ {error_msg}")
                    results["errors"].append(error_msg)
            else:
                results["errors"].append(f"ASR model not ready: ready={_models_ready.get('asr', False)}, model_exists={_asr_model is not None}")
            
            # Test SER if model is ready and audio is sufficient  
            if _models_ready.get("ser", False) and _ser_model is not None:
                try:
                    min_ser_samples = int(1.5 * 16000)  # 1.5s minimum
                    if len(audio_data) >= min_ser_samples:
                        logger.info("😊 Running SER test...")
                        
                        def recognize_emotion_test():
                            result = _ser_model["model"](audio_data, sampling_rate=16000)
                            if result and len(result) > 0:
                                top_result = result[0]
                                return {
                                    "emotion": top_result["label"],
                                    "confidence": float(top_result["score"]),
                                    "all_results": [{"label": r["label"], "score": float(r["score"])} for r in result[:3]]
                                }
                            return None
                        
                        ser_result = await asyncio.get_event_loop().run_in_executor(None, recognize_emotion_test)
                        results["ser_result"] = ser_result
                        
                        if ser_result:
                            logger.info(f"✅ SER result: {ser_result['emotion']} (conf={ser_result['confidence']:.3f})")
                        else:
                            results["errors"].append("SER returned no results")
                            
                    else:
                        results["errors"].append(f"Audio too short for SER: {len(audio_data)} samples < {min_ser_samples} (need 1.5s)")
                        
                except Exception as ser_error:
                    error_msg = f"SER test failed: {ser_error}"
                    logger.error(f"❌ {error_msg}")
                    results["errors"].append(error_msg)
            else:
                results["errors"].append(f"SER model not ready: ready={_models_ready.get('ser', False)}, model_exists={_ser_model is not None}")
            
            return JSONResponse(content=results)
            
        except Exception as processing_error:
            logger.error(f"❌ Audio processing failed: {processing_error}")
            raise HTTPException(status_code=500, detail=f"Audio processing failed: {processing_error}")
        
        finally:
            # Clean up temp file
            try:
                os.unlink(temp_path)
                logger.info(f"🗑️ Cleaned up {temp_path}")
            except:
                pass
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Upload test failed: {e}")
        raise HTTPException(status_code=500, detail=f"Upload test failed: {e}")

@app.get("/test/models_status")
async def test_models_status():
    """Get current status of all models."""
    return {
        "models_ready": _models_ready,
        "models_loaded": {
            "asr": _asr_model is not None,
            "ser": _ser_model is not None
        },
        "timestamp": int(time.time() * 1000)
    }

@app.post("/test/echo_audio")
async def test_echo_audio(wav_file: UploadFile = File(...)):
    """
    Echo back audio file statistics without running inference.
    Useful for testing audio loading and format validation.
    """
    try:
        temp_path = os.path.join(tempfile.gettempdir(), f"echo_{uuid.uuid4().hex[:8]}.wav")
        
        with open(temp_path, 'wb') as f:
            content = await wav_file.read()
            f.write(content)
        
        try:
            import soundfile as sf
            audio_data, sample_rate = sf.read(temp_path, dtype='float32')
            
            # Convert to mono if stereo
            if audio_data.ndim > 1:
                audio_data = np.mean(audio_data, axis=1)
            
            # Compute detailed statistics
            duration_s = len(audio_data) / sample_rate
            rms = np.sqrt(np.mean(audio_data**2))
            rms_db = 20 * np.log10(rms + 1e-12)
            max_amp = np.max(np.abs(audio_data))
            min_val = np.min(audio_data)
            max_val = np.max(audio_data)
            nonzero_count = np.count_nonzero(audio_data)
            nonzero_ratio = nonzero_count / len(audio_data)
            
            # First/last few samples for debugging
            first_10 = audio_data[:10].tolist() if len(audio_data) >= 10 else audio_data.tolist()
            last_10 = audio_data[-10:].tolist() if len(audio_data) >= 10 else []
            
            return {
                "filename": wav_file.filename,
                "file_size_bytes": len(content),
                "samples": len(audio_data),
                "duration_seconds": float(duration_s),
                "sample_rate": int(sample_rate),
                "channels": "mono" if audio_data.ndim == 1 else "stereo_converted",
                "rms": float(rms),
                "rms_db": float(rms_db),
                "max_amplitude": float(max_amp),
                "min_value": float(min_val),
                "max_value": float(max_val),
                "nonzero_samples": int(nonzero_count),
                "nonzero_ratio": float(nonzero_ratio),
                "is_likely_silence": rms < 1e-5 or nonzero_ratio < 0.01,
                "first_10_samples": [float(x) for x in first_10],
                "last_10_samples": [float(x) for x in last_10],
                "sufficient_for_asr": len(audio_data) >= 800,
                "sufficient_for_ser": len(audio_data) >= int(1.5 * 16000),
                "timestamp": int(time.time() * 1000)
            }
            
        finally:
            try:
                os.unlink(temp_path)
            except:
                pass
                
    except Exception as e:
        logger.error(f"❌ Echo test failed: {e}")
        raise HTTPException(status_code=500, detail=f"Echo test failed: {e}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001, log_level="info")