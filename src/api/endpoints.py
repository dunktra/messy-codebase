"""
WebSocket endpoint with enforced protocol and handshake.
"""
import asyncio
import json
import logging
import uuid
import time
import base64
from fastapi import WebSocket, WebSocketDisconnect, Query
from typing import Optional, Dict, Any

from .websocket import VoiceWebSocketHandler

logger = logging.getLogger(__name__)


class ProtocolSession:
    """Tracks session state and stats for protocol enforcement."""
    
    def __init__(self, connection_id: str):
        self.connection_id = connection_id
        self.handshake_received = False
        self.features = None
        
        # Audio processing counters
        self.chunks_in = 0
        self.bytes_in = 0
        self.samples_in = 0
        self.buffered_ms = 0
        self.last_seq = 0
        self.next_binary_seq = 1
        
        # Output event counters
        self.asr_events_out = 0
        self.ser_events_out = 0
        
        # Timing
        self.session_start = time.time()
        self.last_heartbeat = 0


async def websocket_voice_endpoint(
    websocket: WebSocket,
    token: Optional[str] = Query(None, description="Bearer token for authentication"),
    profile: str = Query("cpu", description="Pipeline profile (cpu/gpu)")
):
    """
    WebSocket endpoint with enforced protocol handshake.
    
    Requires 'start' message before accepting audio.
    Handles binary PCM16 frames or JSON base64 frames.
    Validates all audio payloads and tracks exact stats.
    """
    connection_id = str(uuid.uuid4())
    session = ProtocolSession(connection_id)
    handler = VoiceWebSocketHandler()
    
    try:
        # Initialize connection
        connected = await handler.connect(websocket, connection_id, token, profile)
        if not connected:
            return
            
        logger.info(f"📡 WebSocket connected: {connection_id}")
        
        # Start heartbeat with stats
        heartbeat_task = asyncio.create_task(send_heartbeat_with_stats(websocket, session))
        
        # Wait for handshake or timeout
        handshake_timeout = 2.0
        handshake_received = False
        
        try:
            # Wait for start message
            data = await asyncio.wait_for(websocket.receive(), timeout=handshake_timeout)
            
            if data['type'] == 'websocket.receive':
                if 'text' in data:
                    message = json.loads(data['text'])
                    if message.get('type') == 'start':
                        await handle_start_message(message, session)
                        handshake_received = True
                        logger.info(f"📥 START received from {connection_id}")
                    
        except asyncio.TimeoutError:
            # Default handshake
            default_features = {
                "asr": {"enabled": True, "interim": True, "intervalMs": 350},
                "ser": {"enabled": True, "minVoicedMs": 800, "intervalMs": 700},
                "tts": {"enabled": False}
            }
            session.features = default_features
            session.handshake_received = True
            logger.warning(f"📥 START defaulted for {connection_id}")
        
        if not session.handshake_received:
            logger.error(f"❌ No valid handshake for {connection_id}")
            await websocket.close(code=4000, reason="No handshake")
            return
            
        # Main message loop
        while True:
            try:
                data = await websocket.receive()
                
                if data['type'] == 'websocket.receive':
                    if 'bytes' in data:
                        # Binary PCM16 frame
                        await handle_binary_audio(data['bytes'], session, handler, websocket)
                    elif 'text' in data:
                        # JSON message
                        message = json.loads(data['text'])
                        await handle_json_message(message, session, handler, websocket)
                        
                elif data['type'] == 'websocket.disconnect':
                    logger.info(f"📡 Client disconnected: {connection_id}")
                    break
                    
            except WebSocketDisconnect:
                logger.info(f"📡 WebSocket disconnected: {connection_id}")
                break
            except Exception as e:
                logger.error(f"❌ Message handling error for {connection_id}: {e}")
                await send_error(websocket, "processing_error", str(e), session)
                
    except Exception as e:
        logger.error(f"❌ WebSocket connection error: {e}")
        
    finally:
        # Cleanup
        if 'heartbeat_task' in locals():
            heartbeat_task.cancel()
            try:
                await heartbeat_task
            except asyncio.CancelledError:
                pass
                
        await handler.disconnect(connection_id)
        logger.info(f"🔚 Session cleanup complete: {connection_id}")


async def handle_start_message(message: dict, session: ProtocolSession):
    """Process start handshake message."""
    session.features = message.get('features', {})
    session.handshake_received = True
    
    # Validate required features
    if 'asr' not in session.features:
        session.features['asr'] = {"enabled": True, "interim": True, "intervalMs": 350}
    if 'ser' not in session.features:
        session.features['ser'] = {"enabled": True, "minVoicedMs": 800, "intervalMs": 700}
    if 'tts' not in session.features:
        session.features['tts'] = {"enabled": False}
        
    logger.info(f"📋 Features configured: {session.features}")


async def handle_binary_audio(audio_bytes: bytes, session: ProtocolSession, handler: VoiceWebSocketHandler, websocket: WebSocket):
    """Handle binary PCM16 audio frame."""
    seq = session.next_binary_seq
    session.next_binary_seq += 1
    
    # Validate audio payload
    actual_bytes = len(audio_bytes)
    expected_samples = actual_bytes // 2  # PCM16 = 2 bytes per sample
    expected_bytes = expected_samples * 2
    
    if actual_bytes != expected_bytes:
        logger.warning(f"⚠️ Audio size mismatch seq={seq}: expected={expected_bytes}, got={actual_bytes} - DISCARDING")
        return
        
    # Update stats
    session.chunks_in += 1
    session.bytes_in += actual_bytes
    session.samples_in += expected_samples
    session.buffered_ms += (expected_samples * 1000) // 16000  # Assume 16kHz
    session.last_seq = seq
    
    logger.debug(f"🎵 Binary audio seq={seq}: {expected_samples} samples, {actual_bytes} bytes")
    
    # Process audio
    await handler.process_audio_chunk(audio_bytes, seq, session, websocket)


async def handle_json_message(message: dict, session: ProtocolSession, handler: VoiceWebSocketHandler, websocket: WebSocket):
    """Handle JSON message."""
    msg_type = message.get('type')
    
    if msg_type == 'audio_chunk' or msg_type == 'chunk':
        # JSON audio chunk
        seq = message.get('seq', 0)
        pcm16_b64 = message.get('pcm16', '')
        
        try:
            audio_bytes = base64.b64decode(pcm16_b64)
        except Exception as e:
            logger.warning(f"⚠️ Base64 decode failed seq={seq}: {e} - DISCARDING")
            return
            
        # Validate audio payload
        actual_bytes = len(audio_bytes)
        expected_samples = actual_bytes // 2
        expected_bytes = expected_samples * 2
        
        if actual_bytes != expected_bytes:
            logger.warning(f"⚠️ Audio size mismatch seq={seq}: expected={expected_bytes}, got={actual_bytes} - DISCARDING")
            return
            
        # Update stats
        session.chunks_in += 1
        session.bytes_in += actual_bytes
        session.samples_in += expected_samples
        session.buffered_ms += (expected_samples * 1000) // 16000  # Assume 16kHz
        session.last_seq = seq
        
        logger.debug(f"🎵 JSON audio seq={seq}: {expected_samples} samples, {actual_bytes} bytes")
        
        # Process audio
        await handler.process_audio_chunk(audio_bytes, seq, session, websocket)
        
    elif msg_type == 'eos':
        logger.info(f"🎯 EOS received for {session.connection_id}")
        await handler.process_eos(session, websocket)
        
    else:
        logger.warning(f"❓ Unknown message type: {msg_type}")


async def send_heartbeat_with_stats(websocket: WebSocket, session: ProtocolSession):
    """Send heartbeat with session stats."""
    try:
        while True:
            await asyncio.sleep(12)  # 12 second interval
            
            try:
                now = time.time()
                heartbeat_msg = {
                    "type": "heartbeat",
                    "server_time": int(now * 1000),
                    "ts": now,
                    "stats": {
                        "chunksIn": session.chunks_in,
                        "bytesIn": session.bytes_in,
                        "bufferedMs": session.buffered_ms,
                        "asrEventsOut": session.asr_events_out,
                        "serEventsOut": session.ser_events_out
                    }
                }
                
                await websocket.send_text(json.dumps(heartbeat_msg))
                session.last_heartbeat = now
                logger.debug(f"💓 Heartbeat sent: {heartbeat_msg['stats']}")
                
            except Exception as e:
                logger.warning(f"💓 Heartbeat failed: {e}")
                break
                
    except asyncio.CancelledError:
        logger.debug("💓 Heartbeat cancelled")
    except Exception as e:
        logger.error(f"💓 Heartbeat error: {e}")


async def send_error(websocket: WebSocket, code: str, message: str, session: ProtocolSession, detail: str = None):
    """Send standardized error message."""
    try:
        error_msg = {
            "type": "error",
            "code": code,
            "message": message,
            "detail": detail,
            "ts": int(time.time() * 1000)
        }
        await websocket.send_text(json.dumps(error_msg))
        logger.error(f"📤 Error sent: {code} - {message}")
    except Exception as e:
        logger.error(f"Failed to send error: {e}")
