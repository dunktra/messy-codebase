"""
WebSocket handler with exact protocol implementation.
"""
import asyncio
import json
import logging
import base64
import time
import numpy as np
from typing import Optional, Dict, Any
from fastapi import WebSocket

from ..pipeline.manager import VoicePipelineManager
from ..models.messages import (
    ASRInterimMessage, ASRFinalMessage, SERMessage, ErrorMessage
)
from .auth import verify_websocket_token

logger = logging.getLogger(__name__)

# Global pipeline manager - initialized once
_websocket_pipeline: Optional[VoicePipelineManager] = None


# StreamingSession removed - now using pipeline manager directly


async def get_websocket_pipeline() -> VoicePipelineManager:
    """Get or create the WebSocket pipeline manager with fast failure."""
    global _websocket_pipeline
    
    if _websocket_pipeline is None:
        logger.info("🔧 Creating new WebSocket pipeline manager...")
        
        try:
            from ..config.manager import get_config_manager
            config_manager = get_config_manager()
            profile = config_manager.detect_optimal_profile()
            logger.info(f"🔧 Using profile: {profile}")
            
            _websocket_pipeline = VoicePipelineManager(profile)
            
            # Initialize with timeout and fail fast
            await asyncio.wait_for(_websocket_pipeline.initialize(), timeout=30.0)
            
            # Log actual model info after initialization
            asr_config = _websocket_pipeline.pipeline_config.asr
            logger.info(f"🧠 ASR ready: model={asr_config.model_size}, device={asr_config.device}, lang={asr_config.language or 'auto'}")
            
            ser_config = _websocket_pipeline.pipeline_config.ser
            logger.info(f"🧠 SER ready: model={ser_config.model_name}, device={ser_config.device}")
            
        except asyncio.TimeoutError:
            logger.error("❌ Pipeline initialization timed out after 30s!")
            _websocket_pipeline = None
            raise RuntimeError("model_init_timeout")
        except Exception as e:
            logger.error(f"❌ Pipeline initialization failed: {e}")
            _websocket_pipeline = None
            raise RuntimeError(f"model_init_failed: {str(e)}")
        
    return _websocket_pipeline


class VoiceWebSocketHandler:
    """Handles WebSocket voice processing with exact protocol compliance."""
    
    def __init__(self):
        pass  # No longer maintaining sessions - pipeline manager handles state
        
    async def connect(self, websocket: WebSocket, connection_id: str, token: Optional[str], profile: str) -> bool:
        """Initialize connection and pipeline."""
        try:
            # Verify auth
            if not await verify_websocket_token(token):
                await websocket.close(code=4001, reason="Unauthorized")
                return False
                
            await websocket.accept()
            
            # Initialize pipeline with fast failure
            try:
                await get_websocket_pipeline()
            except RuntimeError as e:
                error_msg = {
                    "type": "error",
                    "code": "model_init_failed",
                    "message": str(e),
                    "ts": int(time.time() * 1000)
                }
                await websocket.send_text(json.dumps(error_msg))
                await websocket.close(code=1011, reason="Model initialization failed")
                return False
                
            logger.info(f"✅ WebSocket connected: {connection_id}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Connection failed: {e}")
            return False
            
    async def disconnect(self, connection_id: str):
        """Clean up session."""
        # Session cleanup handled by pipeline manager
        logger.info(f"🔚 Session cleanup: {connection_id}")
        
    async def process_audio_chunk(self, audio_bytes: bytes, seq: int, protocol_session, websocket: WebSocket):
        """Process audio chunk with streaming ASR/SER using the pipeline manager."""
        connection_id = protocol_session.connection_id
        
        try:
            # Get pipeline
            pipeline = await get_websocket_pipeline()
            
            # Convert audio bytes to AudioChunk for pipeline processing
            from ..models.messages import AudioChunk
            import time
            
            audio_chunk = AudioChunk(
                data=audio_bytes,
                timestamp_ms=int(time.time() * 1000),
                sample_rate=16000
            )
            
            logger.info(f"🎵 Processing audio chunk seq={seq}: {len(audio_bytes)} bytes for {connection_id}")
            
            # Process through pipeline manager 
            async for message in pipeline.process_audio_chunk(audio_chunk):
                logger.info(f"📤 Pipeline message: {message.type}")
                
                # Convert pipeline messages to WebSocket protocol
                if hasattr(message, 'type'):
                    if message.type == 'asr_interim':
                        protocol_session.asr_events_out += 1
                        await websocket.send_text(message.json())
                        logger.info(f"📤 ASR(interim)#{protocol_session.asr_events_out}: \"{message.text[:50]}\"")
                        
                    elif message.type == 'asr_final':
                        protocol_session.asr_events_out += 1
                        await websocket.send_text(message.json())
                        logger.info(f"📤 ASR(final)#{protocol_session.asr_events_out}: \"{message.text}\"")
                        
                    elif message.type == 'ser':
                        protocol_session.ser_events_out += 1
                        await websocket.send_text(message.json())
                        logger.info(f"📤 SER#{protocol_session.ser_events_out}: {message.emotion} ({message.confidence:.2f})")
                        
        except Exception as e:
            logger.error(f"❌ Audio chunk processing failed for {connection_id}: {e}")
            import traceback
            logger.error(traceback.format_exc())
            
    async def process_eos(self, protocol_session, websocket: WebSocket):
        """Process end of speech with final results using the pipeline manager."""
        connection_id = protocol_session.connection_id
        
        try:
            # Get pipeline
            pipeline = await get_websocket_pipeline()
            
            logger.info(f"🎯 Processing EOS for {connection_id}")
            
            # Process end of speech through pipeline manager
            async for message in pipeline.process_end_of_speech():
                logger.info(f"📤 EOS Pipeline message: {message.type}")
                
                # Convert pipeline messages to WebSocket protocol
                if hasattr(message, 'type'):
                    if message.type == 'asr_final':
                        protocol_session.asr_events_out += 1
                        await websocket.send_text(message.json())
                        logger.info(f"📤 Final ASR#{protocol_session.asr_events_out}: \"{message.text}\"")
                        
                    elif message.type == 'ser':
                        protocol_session.ser_events_out += 1
                        await websocket.send_text(message.json())
                        logger.info(f"📤 Final SER#{protocol_session.ser_events_out}: {message.emotion} ({message.confidence:.2f})")
                        
                    elif message.type == 'tts':
                        # Optional: handle TTS response
                        await websocket.send_text(message.json())
                        logger.info(f"📤 TTS response sent")
                        
        except Exception as e:
            logger.error(f"❌ EOS processing failed for {connection_id}: {e}")
            import traceback
            logger.error(traceback.format_exc())
        
        # Session cleanup handled by pipeline manager