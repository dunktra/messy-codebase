#!/usr/bin/env python3
"""
Startup script for the voice service that ensures correct Python path.
"""
import sys
import os
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Now import and run the main app
if __name__ == "__main__":
    from main import app
    import uvicorn
    
    host = os.getenv("VOICE_SERVICE_HOST", "0.0.0.0")
    port = int(os.getenv("VOICE_SERVICE_PORT", "8000"))
    debug = os.getenv("VOICE_SERVICE_DEBUG", "false").lower() == "true"
    
    print(f"🚀 Starting voice service on {host}:{port}")
    print(f"📁 Project root: {project_root}")
    print(f"🐍 Python path: {sys.path[:3]}")
    
    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        reload=debug,
        log_level=os.getenv("LOG_LEVEL", "info").lower()
    )