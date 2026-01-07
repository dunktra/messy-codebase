"""
Profile management utilities for CPU/GPU configurations.
"""
import os
import logging
import torch
from typing import Dict, Any, Optional

from ..config.manager import get_config_manager

logger = logging.getLogger(__name__)


class ProfileManager:
    """Manages deployment profiles and hardware detection."""
    
    def __init__(self):
        self.config_manager = get_config_manager()
        
    def detect_hardware_capabilities(self) -> Dict[str, Any]:
        """Detect available hardware capabilities."""
        capabilities = {
            "cpu": {
                "available": True,
                "cores": os.cpu_count() or 1
            },
            "gpu": {
                "available": False,
                "device_count": 0,
                "memory_gb": 0,
                "compute_capability": None
            },
            "memory_gb": self._get_system_memory_gb()
        }
        
        # Check GPU availability
        try:
            if torch.cuda.is_available():
                capabilities["gpu"]["available"] = True
                capabilities["gpu"]["device_count"] = torch.cuda.device_count()
                
                # Get GPU memory for first device
                if capabilities["gpu"]["device_count"] > 0:
                    gpu_memory_bytes = torch.cuda.get_device_properties(0).total_memory
                    capabilities["gpu"]["memory_gb"] = gpu_memory_bytes / (1024**3)
                    
                    # Get compute capability
                    props = torch.cuda.get_device_properties(0)
                    capabilities["gpu"]["compute_capability"] = f"{props.major}.{props.minor}"
                    
                logger.info(f"GPU detected: {capabilities['gpu']}")
            else:
                logger.info("No GPU detected")
                
        except Exception as e:
            logger.warning(f"GPU detection failed: {e}")
            
        return capabilities
        
    def _get_system_memory_gb(self) -> float:
        """Get system memory in GB."""
        try:
            import psutil
            return psutil.virtual_memory().total / (1024**3)
        except ImportError:
            logger.warning("psutil not available, cannot detect system memory")
            return 0.0
            
    def recommend_profile(self) -> str:
        """Recommend optimal profile based on hardware."""
        capabilities = self.detect_hardware_capabilities()
        
        # Check if GPU is available and has sufficient memory
        if capabilities["gpu"]["available"]:
            gpu_memory = capabilities["gpu"]["memory_gb"]
            
            # Require at least 4GB GPU memory for models
            if gpu_memory >= 4.0:
                logger.info(f"Recommending GPU profile (GPU memory: {gpu_memory:.1f}GB)")
                return "gpu"
            else:
                logger.info(f"GPU memory insufficient ({gpu_memory:.1f}GB < 4GB), using CPU profile")
                
        logger.info("Recommending CPU profile")
        return "cpu"
        
    def validate_profile(self, profile_name: str) -> bool:
        """Validate that a profile can run on current hardware."""
        try:
            profiles = self.config_manager.load_profiles()
            
            if profile_name not in profiles["profiles"]:
                logger.error(f"Profile {profile_name} not found")
                return False
                
            profile_config = profiles["profiles"][profile_name]
            capabilities = self.detect_hardware_capabilities()
            
            # Check GPU profile requirements
            if profile_name == "gpu":
                if not capabilities["gpu"]["available"]:
                    logger.error("GPU profile requires CUDA but GPU not available")
                    return False
                    
                if capabilities["gpu"]["memory_gb"] < 4.0:
                    logger.error(f"GPU profile requires 4GB+ GPU memory, found {capabilities['gpu']['memory_gb']:.1f}GB")
                    return False
                    
            # Check CPU requirements
            if capabilities["memory_gb"] < 8.0:
                logger.warning(f"Low system memory: {capabilities['memory_gb']:.1f}GB")
                
            logger.info(f"Profile {profile_name} validated successfully")
            return True
            
        except Exception as e:
            logger.error(f"Profile validation failed: {e}")
            return False
            
    def get_optimal_batch_sizes(self, profile_name: str) -> Dict[str, int]:
        """Get optimal batch sizes for the given profile."""
        capabilities = self.detect_hardware_capabilities()
        
        if profile_name == "gpu" and capabilities["gpu"]["available"]:
            gpu_memory = capabilities["gpu"]["memory_gb"]
            
            # Scale batch sizes based on GPU memory
            if gpu_memory >= 8.0:
                return {"asr": 16, "ser": 8, "tts": 4}
            elif gpu_memory >= 6.0:
                return {"asr": 12, "ser": 6, "tts": 3}
            else:
                return {"asr": 8, "ser": 4, "tts": 2}
        else:
            # CPU profile - conservative batch sizes
            cpu_cores = capabilities["cpu"]["cores"]
            return {
                "asr": min(4, cpu_cores),
                "ser": min(2, cpu_cores // 2),
                "tts": 1
            }
            
    def get_recommended_workers(self, profile_name: str) -> int:
        """Get recommended number of worker processes."""
        capabilities = self.detect_hardware_capabilities()
        
        if profile_name == "gpu":
            # GPU profile - fewer workers due to GPU contention
            return min(2, capabilities["cpu"]["cores"] // 2)
        else:
            # CPU profile - more workers
            return min(4, capabilities["cpu"]["cores"])


# Global profile manager instance
profile_manager = ProfileManager()
