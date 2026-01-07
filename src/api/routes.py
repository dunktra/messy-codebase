"""
REST API routes for the voice service.
"""
import logging
import time
import base64
import numpy as np
import tempfile
import os
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, status, Response, UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import io

from ..models.messages import TTSRequest, ErrorResponse
from ..pipeline.manager import VoicePipelineManager
from ..config.manager import get_config_manager
from .auth import verify_token, optional_verify_token

logger = logging.getLogger(__name__)

# Create API router
router = APIRouter()

# Global pipeline manager for REST endpoints
_rest_pipeline: Optional[VoicePipelineManager] = None

# Test endpoint models
class AudioTestRequest(BaseModel):
    """Request for testing audio processing pipeline."""
    pcm16_base64: str
    sample_rate: int = 16000
    test_asr: bool = True
    test_ser: bool = True
    test_vad: bool = True

class EchoTestRequest(BaseModel):
    """Request for echo test mode."""
    pcm16_base64: str
    sample_rate: int = 16000


async def get_rest_pipeline() -> VoicePipelineManager:
    """Get or create the REST pipeline manager."""
    global _rest_pipeline
    
    if _rest_pipeline is None:
        # Auto-detect optimal profile
        config_manager = get_config_manager()
        profile = config_manager.detect_optimal_profile()
        
        _rest_pipeline = VoicePipelineManager(profile)
        await _rest_pipeline.initialize()
        logger.info("REST pipeline manager initialized")
        
    return _rest_pipeline


@router.post("/tts")
async def synthesize_speech(
    request: TTSRequest,
    token: str = Depends(verify_token),
    pipeline: VoicePipelineManager = Depends(get_rest_pipeline)
) -> Response:
    """
    Synthesize speech from text with emotion control.
    
    Returns WAV audio bytes.
    """
    try:
        start_time = time.time()
        logger.info(f"TTS request: '{request.text[:50]}...' emotion={request.emotion}")
        
        # Validate emotion
        emotion_mapping = get_config_manager().load_emotion_mapping()
        if request.emotion and request.emotion not in emotion_mapping:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid emotion: {request.emotion}. Valid emotions: {list(emotion_mapping.keys())}"
            )
            
        # Validate voice
        voice_config = get_config_manager().get_voice(request.voice_id)
        
        # Synthesize audio
        wav_bytes = await pipeline.synthesize_wav(
            text=request.text,
            emotion=request.emotion or "neutral",
            voice_id=request.voice_id
        )
        
        processing_time = time.time() - start_time
        logger.info(f"TTS completed in {processing_time:.3f}s")
        
        # Return WAV audio
        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={
                "Content-Disposition": "attachment; filename=speech.wav",
                "X-Processing-Time": f"{processing_time:.3f}",
                "X-Voice-ID": voice_config.voice_id,
                "X-Emotion": request.emotion or "neutral"
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"TTS synthesis failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Speech synthesis failed: {str(e)}"
        )


@router.get("/voices")
async def list_voices(token: Optional[str] = Depends(optional_verify_token)):
    """List available voices."""
    try:
        config_manager = get_config_manager()
        voices = config_manager.load_voices()
        
        return {
            "voices": {
                voice_id: {
                    "name": voice.name,
                    "description": voice.description,
                    "gender": voice.gender,
                    "language": voice.language
                }
                for voice_id, voice in voices.items()
            }
        }
        
    except Exception as e:
        logger.error(f"Failed to list voices: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve voice list"
        )


@router.get("/emotions")
async def list_emotions(token: Optional[str] = Depends(optional_verify_token)):
    """List available emotions and their parameters."""
    try:
        config_manager = get_config_manager()
        emotion_mapping = config_manager.load_emotion_mapping()
        
        return {
            "emotions": {
                emotion: {
                    "exaggeration": params.exaggeration,
                    "rate": params.rate,
                    "pitch": params.pitch
                }
                for emotion, params in emotion_mapping.items()
            }
        }
        
    except Exception as e:
        logger.error(f"Failed to list emotions: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve emotion list"
        )


@router.get("/health")
async def health_check():
    """Health check endpoint."""
    try:
        config_manager = get_config_manager()
        
        # Check if we can load configurations
        voices = config_manager.load_voices()
        emotions = config_manager.load_emotion_mapping()
        profiles = config_manager.load_profiles()
        
        return {
            "status": "healthy",
            "timestamp": int(time.time() * 1000),
            "voices_count": len(voices),
            "emotions_count": len(emotions),
            "profiles_count": len(profiles["profiles"]),
            "version": "1.0.0"
        }
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service unhealthy"
        )


@router.get("/stats")
async def get_stats(token: str = Depends(verify_token)):
    """Get service statistics."""
    try:
        from .websocket import websocket_handler
        
        # Get global stats
        ws_stats = websocket_handler.get_all_connections_stats()
        
        # Get REST pipeline stats
        global _rest_pipeline
        rest_stats = _rest_pipeline.get_pipeline_stats() if _rest_pipeline else {}
        
        return {
            "websocket": ws_stats,
            "rest_pipeline": rest_stats,
            "timestamp": int(time.time() * 1000)
        }
        
    except Exception as e:
        logger.error(f"Stats retrieval failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve statistics"
        )


@router.post("/config/reload")
async def reload_config(token: str = Depends(verify_token)):
    """Reload configuration files."""
    try:
        config_manager = get_config_manager()
        config_manager.reload_configs()
        
        logger.info("Configuration reloaded via API")
        
        return {
            "status": "success",
            "message": "Configuration reloaded successfully",
            "timestamp": int(time.time() * 1000)
        }
        
    except Exception as e:
        logger.error(f"Config reload failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Configuration reload failed: {str(e)}"
        )


# TEST ENDPOINTS FOR AUDIO PIPELINE VALIDATION (per user requirements)

@router.post("/test/audio")
async def test_audio_pipeline(
    request: AudioTestRequest,
    token: str = Depends(verify_token)
):
    """Test audio processing pipeline with uploaded audio data."""
    try:
        start_time = time.time()
        logger.info(f"Audio pipeline test started - ASR: {request.test_asr}, SER: {request.test_ser}, VAD: {request.test_vad}")
        
        # Decode base64 audio
        try:
            audio_bytes = base64.b64decode(request.pcm16_base64, validate=True)
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid base64 audio data: {e}"
            )
        
        # Validate PCM16 format
        if len(audio_bytes) % 2 != 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Audio data length must be even (PCM16 format)"
            )
        
        # Convert to numpy array for processing
        pcm_samples = np.frombuffer(audio_bytes, dtype='<i2')  # little-endian int16
        pcm_float32 = pcm_samples.astype(np.float32) / 32768.0
        
        # Audio quality analysis
        rms = float(np.sqrt(np.mean(pcm_float32**2)))
        nonzero_ratio = float(np.count_nonzero(pcm_samples) / len(pcm_samples))
        max_amp = int(np.max(np.abs(pcm_samples)))
        duration_ms = len(pcm_samples) / request.sample_rate * 1000
        
        results = {
            "audio_analysis": {
                "samples": len(pcm_samples),
                "duration_ms": duration_ms,
                "sample_rate": request.sample_rate,
                "rms": rms,
                "nonzero_ratio": nonzero_ratio,
                "max_amplitude": max_amp,
                "is_silence": rms < 1e-5 or nonzero_ratio < 0.01
            }
        }
        
        # Test ASR if requested and model is available
        if request.test_asr:
            try:
                from .websocket_realtime import _asr_model, _models_ready
                if _models_ready.get("asr") and _asr_model:
                    asr_result = _asr_model["model"].transcribe(
                        pcm_float32,
                        language="en",
                        task="transcribe",
                        temperature=0.0,
                        verbose=False
                    )
                    results["asr"] = {
                        "text": asr_result.get("text", "").strip(),
                        "segments": len(asr_result.get("segments", [])),
                        "status": "success"
                    }
                else:
                    results["asr"] = {"status": "model_not_ready"}
            except Exception as e:
                results["asr"] = {"status": "error", "error": str(e)}
        
        # Test SER if requested and model is available  
        if request.test_ser and len(pcm_float32) >= int(1.5 * request.sample_rate):
            try:
                from .websocket_realtime import _ser_model, _models_ready
                if _models_ready.get("ser") and _ser_model:
                    ser_result = _ser_model["model"](pcm_float32, sampling_rate=request.sample_rate)
                    if ser_result and len(ser_result) > 0:
                        top_result = ser_result[0]
                        results["ser"] = {
                            "emotion": top_result["label"],
                            "confidence": top_result["score"],
                            "status": "success"
                        }
                    else:
                        results["ser"] = {"status": "no_result"}
                else:
                    results["ser"] = {"status": "model_not_ready"}
            except Exception as e:
                results["ser"] = {"status": "error", "error": str(e)}
        elif request.test_ser:
            results["ser"] = {"status": "insufficient_audio", "min_duration_s": 1.5}
        
        # Test VAD if requested and model is available
        if request.test_vad:
            try:
                from .websocket_realtime import _vad_model, _models_ready
                if _models_ready.get("vad") and _vad_model:
                    # Convert to tensor format for VAD
                    import torch
                    audio_tensor = torch.from_numpy(pcm_float32)
                    vad_result = _vad_model["iterator"](audio_tensor)
                    results["vad"] = {
                        "is_speech": bool(vad_result),
                        "status": "success"
                    }
                else:
                    results["vad"] = {"status": "model_not_ready"}
            except Exception as e:
                results["vad"] = {"status": "error", "error": str(e)}
        
        processing_time = time.time() - start_time
        results["processing_time_s"] = processing_time
        results["timestamp"] = int(time.time() * 1000)
        
        logger.info(f"Audio pipeline test completed in {processing_time:.3f}s")
        return results
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Audio pipeline test failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Audio pipeline test failed: {str(e)}"
        )


@router.post("/test/echo")
async def test_echo_mode(
    request: EchoTestRequest,
    token: str = Depends(verify_token)
):
    """Echo test mode - returns buffer stats instead of inference results."""
    try:
        logger.info("Echo test mode - analyzing audio buffer")
        
        # Decode base64 audio
        try:
            audio_bytes = base64.b64decode(request.pcm16_base64, validate=True)
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid base64 audio data: {e}"
            )
        
        # Validate PCM16 format
        if len(audio_bytes) % 2 != 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Audio data length must be even (PCM16 format)"
            )
        
        # Convert and analyze
        pcm_samples = np.frombuffer(audio_bytes, dtype='<i2')
        pcm_float32 = pcm_samples.astype(np.float32) / 32768.0
        
        # Comprehensive buffer analysis
        rms = np.sqrt(np.mean(pcm_float32**2))
        rms_dbfs = 20 * np.log10(rms + 1e-12)
        
        echo_stats = {
            "echo_mode": True,
            "buffer_analysis": {
                "length_samples": len(pcm_samples),
                "length_bytes": len(audio_bytes),
                "duration_ms": len(pcm_samples) / request.sample_rate * 1000,
                "sample_rate": request.sample_rate,
                "rms": float(rms),
                "rms_dbfs": float(rms_dbfs),
                "max_amplitude": int(np.max(np.abs(pcm_samples))),
                "min_amplitude": int(np.min(pcm_samples)),
                "zero_crossings": int(np.sum(np.diff(np.sign(pcm_samples)) != 0)),
                "nonzero_samples": int(np.count_nonzero(pcm_samples)),
                "nonzero_ratio": float(np.count_nonzero(pcm_samples) / len(pcm_samples)),
                "first_10_samples": pcm_samples[:10].tolist(),
                "last_10_samples": pcm_samples[-10:].tolist()
            },
            "quality_flags": {
                "is_silence": rms < 1e-5,
                "is_mostly_zeros": np.count_nonzero(pcm_samples) / len(pcm_samples) < 0.01,
                "has_clipping": np.any(np.abs(pcm_samples) >= 32767),
                "sufficient_for_asr": len(pcm_samples) >= 240,
                "sufficient_for_ser": len(pcm_samples) >= int(1.5 * request.sample_rate)
            },
            "timestamp": int(time.time() * 1000)
        }
        
        logger.info(f"Echo test completed - RMS: {rms_dbfs:.1f}dBFS, Samples: {len(pcm_samples)}")
        return echo_stats
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Echo test failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Echo test failed: {str(e)}"
        )


@router.post("/test/upload")
async def test_upload_wav(
    file: UploadFile = File(...),
    test_asr: bool = True,
    test_ser: bool = True,
    test_vad: bool = True,
    token: str = Depends(verify_token)
):
    """Test audio pipeline with uploaded WAV file."""
    try:
        if not file.filename.endswith('.wav'):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Only WAV files are supported"
            )
        
        # Read uploaded file
        wav_data = await file.read()
        
        # Save to temporary file and process with soundfile
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
            tmp_file.write(wav_data)
            tmp_file.flush()
            
            try:
                # Load audio with soundfile for proper format handling
                try:
                    import soundfile as sf
                    audio_data, sample_rate = sf.read(tmp_file.name, dtype=np.float32)
                    logger.info(f"Loaded WAV: {len(audio_data)} samples at {sample_rate}Hz")
                except ImportError:
                    raise HTTPException(
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        detail="soundfile library not available for WAV processing"
                    )
                
                # Ensure mono
                if audio_data.ndim > 1:
                    audio_data = np.mean(audio_data, axis=1)
                
                # Resample to 16kHz if needed
                if sample_rate != 16000:
                    logger.info(f"Resampling from {sample_rate}Hz to 16000Hz")
                    # Simple resampling (for production, use a proper resampling library)
                    ratio = sample_rate / 16000
                    new_length = int(len(audio_data) / ratio)
                    indices = np.linspace(0, len(audio_data) - 1, new_length)
                    audio_data = np.interp(indices, np.arange(len(audio_data)), audio_data)
                    sample_rate = 16000
                
                # Convert to base64 PCM16 for processing
                pcm16 = (audio_data * 32767).astype(np.int16)
                pcm16_bytes = pcm16.tobytes()
                pcm16_b64 = base64.b64encode(pcm16_bytes).decode('ascii')
                
                # Use the existing audio test endpoint
                test_request = AudioTestRequest(
                    pcm16_base64=pcm16_b64,
                    sample_rate=sample_rate,
                    test_asr=test_asr,
                    test_ser=test_ser,
                    test_vad=test_vad
                )
                
                # Call the audio test function directly
                from .routes import test_audio_pipeline
                results = await test_audio_pipeline(test_request, token)
                results["source_file"] = file.filename
                results["original_sample_rate"] = sample_rate
                
                return results
                
            finally:
                # Clean up temporary file
                try:
                    os.unlink(tmp_file.name)
                except:
                    pass
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"WAV upload test failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"WAV upload test failed: {str(e)}"
        )
