"""
Configuration management system for the voice service.
"""
import json
import os
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from functools import lru_cache

from ..models.messages import EmotionMapping, VoiceConfig

logger = logging.getLogger(__name__)


class ConfigManager:
    """Manages configuration loading and hot-reloading for the voice service."""
    
    def __init__(self, config_dir: Optional[str] = None):
        self.config_dir = Path(config_dir) if config_dir else Path(__file__).parent.parent.parent / "config"
        self._emotion_mapping: Optional[Dict[str, EmotionMapping]] = None
        self._voices: Optional[Dict[str, VoiceConfig]] = None
        self._profiles: Optional[Dict[str, Any]] = None
        
    def _load_json_file(self, filename: str) -> Dict[str, Any]:
        """Load and parse a JSON configuration file."""
        file_path = self.config_dir / filename
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.error(f"Configuration file not found: {file_path}")
            raise
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in {file_path}: {e}")
            raise
            
    def load_emotion_mapping(self) -> Dict[str, EmotionMapping]:
        """Load emotion mapping configuration."""
        if self._emotion_mapping is None:
            config = self._load_json_file("emotion_mapping.json")
            self._emotion_mapping = {}
            
            for emotion, params in config["emotion_mapping"].items():
                self._emotion_mapping[emotion] = EmotionMapping(**params)
                
            logger.info(f"Loaded emotion mapping for {len(self._emotion_mapping)} emotions")
            
        return self._emotion_mapping
        
    def load_voices(self) -> Dict[str, VoiceConfig]:
        """Load voice configurations."""
        if self._voices is None:
            config = self._load_json_file("voices.json")
            self._voices = {}
            
            for voice_id, voice_data in config["voices"].items():
                # Don't pass voice_id twice since it's already in voice_data
                voice_data_copy = voice_data.copy()
                if "voice_id" not in voice_data_copy:
                    voice_data_copy["voice_id"] = voice_id
                self._voices[voice_id] = VoiceConfig(**voice_data_copy)
                
            logger.info(f"Loaded {len(self._voices)} voice configurations")
            
        return self._voices
        
    def load_profiles(self) -> Dict[str, Any]:
        """Load deployment profiles (CPU/GPU configurations)."""
        if self._profiles is None:
            self._profiles = self._load_json_file("profiles.json")
            logger.info(f"Loaded {len(self._profiles['profiles'])} deployment profiles")
            
        return self._profiles
        
    def get_emotion_params(self, emotion: str, confidence: float) -> EmotionMapping:
        """Get TTS parameters for a given emotion and confidence."""
        emotion_mapping = self.load_emotion_mapping()
        
        # Load confidence threshold from emotion mapping config
        config = self._load_json_file("emotion_mapping.json")
        threshold = config.get("confidence_threshold", 0.55)
        
        # Use neutral if confidence is below threshold
        if confidence < threshold:
            emotion = "neutral"
            
        # Use "other" for unknown emotions
        if emotion not in emotion_mapping:
            emotion = "other"
            
        return emotion_mapping[emotion]
        
    def get_voice(self, voice_id: Optional[str] = None) -> VoiceConfig:
        """Get voice configuration by ID or default."""
        voices = self.load_voices()
        
        if voice_id is None:
            # Get default voice from config
            config = self._load_json_file("voices.json")
            voice_id = config.get("default_voice", "default")
            
        if voice_id not in voices:
            logger.warning(f"Voice {voice_id} not found, using default")
            config = self._load_json_file("voices.json")
            voice_id = config.get("default_voice", "default")
            
        return voices[voice_id]
        
    def get_profile(self, profile_name: Optional[str] = None) -> Dict[str, Any]:
        """Get deployment profile configuration."""
        profiles_config = self.load_profiles()
        profiles = profiles_config["profiles"]
        
        if profile_name is None:
            profile_name = profiles_config.get("default_profile", "cpu")
            
        if profile_name not in profiles:
            logger.warning(f"Profile {profile_name} not found, using CPU profile")
            profile_name = "cpu"
            
        return profiles[profile_name]
        
    def detect_optimal_profile(self) -> str:
        """Auto-detect the optimal profile based on available hardware."""
        try:
            import torch
            if torch.cuda.is_available():
                logger.info("CUDA detected, using GPU profile")
                return "gpu"
        except ImportError:
            logger.info("PyTorch not available, using CPU profile")
            
        logger.info("No GPU detected, using CPU profile")
        return "cpu"
        
    def reload_configs(self) -> None:
        """Reload all configuration files (for hot-reloading)."""
        logger.info("Reloading all configuration files")
        self._emotion_mapping = None
        self._voices = None
        self._profiles = None
        
        # Pre-load to validate
        self.load_emotion_mapping()
        self.load_voices()
        self.load_profiles()
        logger.info("Configuration reload completed")


# Global configuration manager instance
@lru_cache(maxsize=1)
def get_config_manager() -> ConfigManager:
    """Get the global configuration manager instance."""
    return ConfigManager()
