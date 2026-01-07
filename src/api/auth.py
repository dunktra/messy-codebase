"""
Authentication middleware for the voice service.
"""
import os
import logging
from fastapi import HTTPException, status, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from typing import Optional

logger = logging.getLogger(__name__)

# Security scheme
security = HTTPBearer()


def get_bearer_token() -> str:
    """Get the bearer token from environment variables."""
    token = os.getenv("BEARER_TOKEN")
    if not token:
        logger.warning("No BEARER_TOKEN set in environment")
        return "default_dev_token"  # Default for development
    return token


async def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)) -> str:
    """Verify the bearer token."""
    expected_token = get_bearer_token()
    
    if credentials.credentials != expected_token:
        logger.warning("Invalid authentication token provided")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    return credentials.credentials


async def verify_websocket_token(token: Optional[str]) -> bool:
    """Verify WebSocket authentication token."""
    if not token:
        logger.warning("No token provided for WebSocket connection")
        return False
        
    expected_token = get_bearer_token()
    
    logger.info(f"🔐 WS Auth: received='{token}', expected='{expected_token}', match={token == expected_token}")
    
    if token != expected_token:
        logger.warning("Invalid WebSocket authentication token")
        return False
        
    return True


# Optional dependency for endpoints that need auth
OptionalAuth = Optional[str]


async def optional_verify_token(credentials: Optional[HTTPAuthorizationCredentials] = Depends(HTTPBearer(auto_error=False))) -> OptionalAuth:
    """Optional token verification for development endpoints."""
    if credentials is None:
        return None
        
    try:
        return await verify_token(credentials)
    except HTTPException:
        return None
