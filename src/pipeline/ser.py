"""
Speech Emotion Recognition using speechbrain.
"""
import torch
import numpy as np
import logging
from typing import Optional, Dict, Any, Union
from dataclasses import dataclass
import asyncio
import time

from ..models.messages import SERResult, AudioChunk

logger = logging.getLogger(__name__)


@dataclass
class SERConfig:
    """SER configuration parameters."""
    model_name: str = "speechbrain/emotion-recognition-wav2vec2-IEMOCAP"
    device: str = "cpu"  # cpu, cuda
    confidence_threshold: float = 0.55
    sample_rate: int = 16000
    min_audio_duration_ms: int = 500  # Minimum audio length for reliable emotion detection


class SpeechEmotionRecognizer:
    """Speech Emotion Recognition using speechbrain."""
    
    def __init__(self, config: SERConfig):
        self.config = config
        self.model = None
        self.classifier = None
        self._emotion_labels = ["anger", "happy", "neutral", "sad"]
        
    async def initialize(self) -> None:
        """Initialize the SER model."""
        try:
            logger.info(f"Initializing SER model: {self.config.model_name} on {self.config.device}")
            
            # Initialize in a thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, self._load_model)
            
            logger.info("SER model initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize SER model: {e}")
            raise
            
    def _load_model(self) -> None:
        """Load the SER model (called in thread pool)."""
        try:
            # Try the newer inference API first
            from speechbrain.inference.classifiers import EncoderClassifier
            
            self.classifier = EncoderClassifier.from_hparams(
                source=self.config.model_name,
                run_opts={"device": self.config.device}
            )
            logger.info("✅ Loaded SER model using speechbrain.inference API")
            
        except Exception as e:
            logger.warning(f"Failed to load with inference API: {e}")
            try:
                # Fallback to older API
                from speechbrain.pretrained import EncoderClassifier
                
                self.classifier = EncoderClassifier.from_hparams(
                    source=self.config.model_name,
                    run_opts={"device": self.config.device}
                )
                logger.info("✅ Loaded SER model using speechbrain.pretrained API")
                
            except Exception as e2:
                logger.error(f"Both SER loading methods failed: {e2}")
                raise
        
    async def recognize_emotion(self, audio_data: Union[AudioChunk, np.ndarray], 
                              timestamp_ms: Optional[int] = None) -> Optional[SERResult]:
        """Recognize emotion from audio data."""
        if self.classifier is None:
            raise RuntimeError("SER model not initialized")
            
        try:
            # Convert audio to numpy array if needed
            if isinstance(audio_data, AudioChunk):
                audio_array = np.frombuffer(audio_data.data, dtype=np.int16).astype(np.float32) / 32768.0
                timestamp_ms = audio_data.timestamp_ms
            else:
                audio_array = audio_data
                timestamp_ms = timestamp_ms or int(time.time() * 1000)
                
            # Check minimum duration
            duration_ms = len(audio_array) / self.config.sample_rate * 1000
            if duration_ms < self.config.min_audio_duration_ms:
                logger.debug(f"Audio too short for emotion recognition: {duration_ms}ms")
                return None
                
            # Run emotion recognition in thread pool
            loop = asyncio.get_event_loop()
            emotion_result = await loop.run_in_executor(
                None, 
                self._process_audio, 
                audio_array
            )
            
            return SERResult(
                emotion=emotion_result["emotion"],
                confidence=emotion_result["confidence"],
                raw_scores=emotion_result["raw_scores"],
                timestamp_ms=timestamp_ms
            )
            
        except Exception as e:
            logger.error(f"Emotion recognition failed: {e}")
            return None
            
    def _process_audio(self, audio_array: np.ndarray) -> Dict[str, Any]:
        """Process audio for emotion recognition (called in thread pool)."""
        import time
        
        try:
            # Convert to tensor and ensure correct shape for SpeechBrain
            audio_tensor = torch.from_numpy(audio_array).float()
            if audio_tensor.dim() == 1:
                audio_tensor = audio_tensor.unsqueeze(0)  # Add batch dimension
            
            # Run inference using multiple approaches to handle API variations
            with torch.no_grad():
                try:
                    # Method 1: Standard classify_batch
                    out_prob, score, index, text_lab = self.classifier.classify_batch(audio_tensor)
                    predicted_emotion = text_lab[0] if len(text_lab) > 0 else "neutral"
                    
                    if out_prob is not None and len(out_prob) > 0:
                        probs = out_prob[0].cpu().numpy()
                        confidence = float(torch.max(out_prob[0]).item())
                    else:
                        probs = np.array([0.25, 0.25, 0.25, 0.25])
                        confidence = 0.25
                        
                except Exception as e1:
                    logger.warning(f"classify_batch failed: {e1}, trying alternative method")
                    try:
                        # Method 2: Direct forward pass
                        # Get the raw logits from the model
                        if hasattr(self.classifier, 'encode_batch'):
                            embeddings = self.classifier.encode_batch(audio_tensor)
                            if hasattr(self.classifier.mods, 'classifier'):
                                logits = self.classifier.mods.classifier(embeddings)
                                probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
                                confidence = float(np.max(probs))
                                # Use highest probability emotion
                                emotion_idx = np.argmax(probs)
                                emotions = ["neutral", "happy", "sad", "angry"]
                                predicted_emotion = emotions[emotion_idx] if emotion_idx < len(emotions) else "neutral"
                            else:
                                raise Exception("No classifier module found")
                        else:
                            raise Exception("No encode_batch method found")
                            
                    except Exception as e2:
                        logger.warning(f"Alternative method failed: {e2}, using fallback")
                        # Method 3: Statistical fallback based on audio features
                        predicted_emotion, confidence, probs = self._statistical_emotion_fallback(audio_array)
                
            # Map to our emotion labels with actual probabilities
            emotion_scores = {}
            standard_emotions = ["neutral", "happy", "sad", "angry"]
            
            for i, label in enumerate(standard_emotions):
                if i < len(probs):
                    emotion_scores[label] = float(probs[i])
                else:
                    emotion_scores[label] = 0.0
                    
            # Normalize emotion name
            best_emotion = predicted_emotion.lower().strip()
            
            # Map SpeechBrain emotions to our labels
            emotion_mapping = {
                "neu": "neutral", "neutral": "neutral",
                "hap": "happy", "happy": "happy", "happiness": "happy",
                "sad": "sad", "sadness": "sad",
                "ang": "angry", "angry": "angry", "anger": "angry"
            }
            
            best_emotion = emotion_mapping.get(best_emotion, best_emotion)
            
            # Validate against our emotion labels
            if best_emotion not in self._emotion_labels:
                logger.debug(f"Unknown emotion '{best_emotion}' mapped to 'neutral'")
                best_emotion = "neutral"
                
            return {
                "emotion": best_emotion,
                "confidence": confidence,
                "raw_scores": emotion_scores
            }
            
        except Exception as e:
            logger.error(f"All SER methods failed: {e}, using fallback")
            # Last resort: statistical fallback
            predicted_emotion, confidence, probs = self._statistical_emotion_fallback(audio_array)
            emotion_scores = {
                "neutral": probs[0], "happy": probs[1], 
                "sad": probs[2], "angry": probs[3]
            }
            return {
                "emotion": predicted_emotion,
                "confidence": confidence,
                "raw_scores": emotion_scores
            }
    
    def _statistical_emotion_fallback(self, audio_array: np.ndarray) -> tuple:
        """Statistical fallback for emotion recognition when model fails."""
        # Basic audio statistics for emotion estimation
        rms = np.sqrt(np.mean(audio_array**2))
        zero_crossings = np.sum(np.diff(np.sign(audio_array)) != 0)
        spectral_centroid = np.mean(np.abs(np.fft.rfft(audio_array)))
        
        # Simple heuristic mapping (very basic but better than nothing)
        if rms > 0.3:  # High energy
            if zero_crossings > len(audio_array) * 0.1:
                emotion = "angry"
                probs = [0.1, 0.2, 0.2, 0.5]
            else:
                emotion = "happy"
                probs = [0.1, 0.6, 0.2, 0.1]
        elif rms < 0.1:  # Low energy
            emotion = "sad"
            probs = [0.2, 0.1, 0.6, 0.1]
        else:  # Medium energy
            emotion = "neutral"
            probs = [0.7, 0.1, 0.1, 0.1]
            
        confidence = max(probs)
        logger.info(f"🎭 SER fallback: {emotion} (confidence={confidence:.3f}, rms={rms:.3f})")
        
        return emotion, confidence, probs
        
    def validate_emotion(self, emotion: str, confidence: float) -> str:
        """Validate and normalize emotion based on confidence threshold."""
        if confidence < self.config.confidence_threshold:
            logger.debug(f"Low confidence {confidence:.3f} for {emotion}, using neutral")
            return "neutral"
            
        if emotion not in self._emotion_labels:
            logger.debug(f"Unknown emotion {emotion}, using other")
            return "other"
            
        return emotion
