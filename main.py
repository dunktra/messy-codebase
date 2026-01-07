"""
Main FastAPI application for the Emotion-Aware Voice Service.
"""
import os
import logging
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from src.api.routes import router as api_router
from src.api.endpoints import websocket_voice_endpoint
from src.config.manager import get_config_manager
from src.utils.performance import performance_monitor
from src.api.websocket_realtime import handle_websocket_connection

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO")),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    logger.info("Starting Emotion-Aware Voice Service v1.0")
    
    try:
        # Initialize configuration manager
        config_manager = get_config_manager()
        
        # Auto-detect optimal profile if set to auto
        profile = os.getenv("PROFILE", "auto")
        if profile == "auto":
            profile = config_manager.detect_optimal_profile()
            logger.info(f"Auto-detected profile: {profile}")
            
        # Validate configurations
        config_manager.load_emotion_mapping()
        config_manager.load_voices()
        config_manager.load_profiles()
        
        # Warm up REST pipeline to reduce first-call latency
        logger.info("Warming up REST pipeline...")
        from src.api.routes import get_rest_pipeline
        try:
            rest_pipeline = await get_rest_pipeline()
            logger.info("REST pipeline warmed up successfully")
        except Exception as e:
            logger.warning(f"REST pipeline warm-up failed: {e}")
            
        # Warm up WebSocket pipeline to reduce first-connection latency
        logger.info("Warming up WebSocket pipeline...")
        from src.api.websocket import get_websocket_pipeline
        try:
            websocket_pipeline = await get_websocket_pipeline()
            logger.info("WebSocket pipeline warmed up successfully")
        except Exception as e:
            logger.warning(f"WebSocket pipeline warm-up failed: {e}")
        
        # Start realtime WebSocket model loading immediately 
        logger.info("Starting realtime WebSocket model loading...")
        from src.api.websocket_realtime import load_models_background, start_task_monitoring
        asyncio.create_task(load_models_background())
        
        # Start task monitoring for debugging
        start_task_monitoring()
        
        logger.info("Voice service startup completed successfully")
        
        yield
        
    except Exception as e:
        logger.error(f"Startup failed: {e}")
        raise
    finally:
        # Shutdown
        logger.info("Shutting down voice service")


# Create FastAPI application
app = FastAPI(
    title="Emotion-Aware Voice Service",
    description="Real-time voice processing with emotion recognition and adaptive TTS",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(api_router, prefix="/api/v1", tags=["voice"])

# WebSocket endpoint - NEW real-time implementation
@app.websocket("/voice")
async def voice_websocket(websocket: WebSocket, token: str = None, profile: str = "cpu"):
    """Real-time WebSocket endpoint with asyncio.Queue-based processing."""
    await handle_websocket_connection(websocket, token, profile)


# Root endpoint
@app.get("/")
async def root():
    """Root endpoint with service information."""
    return {
        "service": "Emotion-Aware Voice Service",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "websocket": "/voice",
            "rest_api": "/api/v1",
            "health": "/api/v1/health",
            "docs": "/docs"
        }
    }


if __name__ == "__main__":
    import uvicorn
    
    host = os.getenv("VOICE_SERVICE_HOST", "0.0.0.0")
    port = int(os.getenv("VOICE_SERVICE_PORT", "8000"))
    debug = os.getenv("VOICE_SERVICE_DEBUG", "false").lower() == "true"
    
    logger.info(f"Starting server on {host}:{port}")
    
    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        reload=debug,
        log_level=os.getenv("LOG_LEVEL", "info").lower()
    )
