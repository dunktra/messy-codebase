#!/usr/bin/env python3
"""
Development runner script for the voice service.
"""
import os
import sys
import logging
import subprocess
from pathlib import Path

# Add src to Python path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

def setup_development_environment():
    """Set up development environment variables."""
    env_vars = {
        "VOICE_SERVICE_HOST": "127.0.0.1",
        "VOICE_SERVICE_PORT": "8000", 
        "VOICE_SERVICE_DEBUG": "true",
        "BEARER_TOKEN": "dev_token_12345",
        "PROFILE": "auto",
        "LOG_LEVEL": "DEBUG",
        "ASR_PARTIAL_INTERVAL_MS": "300",
        "EMOTION_DEBOUNCE_MS": "400"
    }
    
    for key, value in env_vars.items():
        if key not in os.environ:
            os.environ[key] = value
            
    print("Development environment configured")
    print(f"Service will run on: http://{env_vars['VOICE_SERVICE_HOST']}:{env_vars['VOICE_SERVICE_PORT']}")
    print(f"Bearer token: {env_vars['BEARER_TOKEN']}")
    print(f"Profile: {env_vars['PROFILE']}")


def check_dependencies():
    """Check if required dependencies are available."""
    required_packages = [
        "fastapi",
        "uvicorn", 
        "torch",
        "numpy"
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
            
    if missing_packages:
        print(f"Missing packages: {', '.join(missing_packages)}")
        print("Run: pip install -r requirements.txt")
        return False
        
    return True


def main():
    """Main development runner."""
    print("=" * 50)
    print("Emotion-Aware Voice Service - Development Mode")
    print("=" * 50)
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
        
    # Setup environment
    setup_development_environment()
    
    # Import and run
    try:
        import uvicorn
        from main import app
        
        uvicorn.run(
            app,
            host=os.getenv("VOICE_SERVICE_HOST", "127.0.0.1"),
            port=int(os.getenv("VOICE_SERVICE_PORT", "8000")),
            reload=True,
            log_level=os.getenv("LOG_LEVEL", "info").lower()
        )
        
    except KeyboardInterrupt:
        print("\nService stopped by user")
    except Exception as e:
        print(f"Failed to start service: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
