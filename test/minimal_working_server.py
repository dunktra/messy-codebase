#!/usr/bin/env python3
"""
Minimal working voice server for testing connection issues
"""
import asyncio
import json
import base64
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Query
import uvicorn
import logging
import time
from typing import Optional, Dict

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Minimal Working Voice Server")

# Simple connection tracking
active_connections: Dict[str, WebSocket] = {}

@app.websocket("/voice")
async def websocket_voice_endpoint(
    websocket: WebSocket,
    token: Optional[str] = Query(None),
    profile: str = Query("cpu")
):
    """Minimal WebSocket endpoint for testing"""
    connection_id = f"conn_{int(time.time() * 1000)}"
    
    try:
        await websocket.accept()
        active_connections[connection_id] = websocket
        logger.info(f"✅ WebSocket connected: {connection_id}")
        
        while True:
            try:
                data = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
                message = json.loads(data)
                msg_type = message.get("type")
                
                if msg_type == "start":
                    logger.info("🚀 Start handshake received")
                    await websocket.send_text(json.dumps({
                        "type": "ready",
                        "message": "Minimal server ready",
                        "timestamp": int(time.time() * 1000)
                    }))
                    logger.info("📤 Ready response sent")
                
                elif msg_type in ["chunk", "audio_chunk", "audio"]:
                    # Just acknowledge audio chunks
                    await websocket.send_text(json.dumps({
                        "type": "ser",
                        "emotion": "test",
                        "confidence": 0.5,
                        "timestamp": int(time.time() * 1000)
                    }))
                
                elif msg_type == "eos":
                    logger.info("🎯 EOS received")
                    await websocket.send_text(json.dumps({
                        "type": "finalized",
                        "message": "Minimal test completed",
                        "timestamp": int(time.time() * 1000)
                    }))
                    logger.info("📤 Finalized sent")
                
            except asyncio.TimeoutError:
                logger.info(f"WebSocket timeout for {connection_id}")
                break
            except WebSocketDisconnect:
                logger.info(f"WebSocket client disconnected: {connection_id}")
                break
            except Exception as e:
                logger.error(f"Message processing error: {e}")
                break
    
    except Exception as e:
        logger.error(f"WebSocket connection error: {e}")
    finally:
        active_connections.pop(connection_id, None)
        logger.info(f"🔌 Connection {connection_id} cleaned up")

@app.get("/health")
async def health_check():
    """Simple health check"""
    return {
        "status": "ok",
        "active_connections": len(active_connections),
        "timestamp": int(time.time() * 1000)
    }

if __name__ == "__main__":
    logger.info("🚀 Starting minimal working voice server on port 8000...")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")