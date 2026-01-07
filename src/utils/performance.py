"""
Performance monitoring and metrics collection.
"""
import time
import logging
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
from contextlib import asynccontextmanager
import asyncio

logger = logging.getLogger(__name__)


@dataclass
class LatencyMetrics:
    """Latency metrics for pipeline components."""
    vad_latency_ms: float = 0.0
    asr_latency_ms: float = 0.0
    ser_latency_ms: float = 0.0
    tts_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    first_audio_frame_ms: float = 0.0


@dataclass
class PerformanceStats:
    """Performance statistics collector."""
    requests_processed: int = 0
    audio_chunks_processed: int = 0
    emotions_detected: int = 0
    tts_requests: int = 0
    
    # Latency tracking
    avg_vad_latency_ms: float = 0.0
    avg_asr_latency_ms: float = 0.0
    avg_ser_latency_ms: float = 0.0
    avg_tts_latency_ms: float = 0.0
    avg_total_latency_ms: float = 0.0
    
    # Error tracking
    vad_errors: int = 0
    asr_errors: int = 0
    ser_errors: int = 0
    tts_errors: int = 0
    
    # Performance targets (from PRD)
    target_tts_first_frame_gpu_ms: float = 600.0
    target_tts_first_frame_cpu_ms: float = 1200.0
    target_asr_partial_latency_ms: float = 300.0
    target_ser_latency_ms: float = 200.0


class PerformanceMonitor:
    """Performance monitoring and metrics collection."""
    
    def __init__(self):
        self.stats = PerformanceStats()
        self._latency_history: Dict[str, list] = {
            "vad": [],
            "asr": [],
            "ser": [],
            "tts": [],
            "total": []
        }
        self._max_history_size = 1000
        
    @asynccontextmanager
    async def measure_latency(self, component: str):
        """Context manager to measure latency for a component."""
        start_time = time.time()
        error_occurred = False
        
        try:
            yield
        except Exception as e:
            error_occurred = True
            self._increment_error_count(component)
            raise
        finally:
            latency_ms = (time.time() - start_time) * 1000
            
            if not error_occurred:
                self._record_latency(component, latency_ms)
                
    def _record_latency(self, component: str, latency_ms: float) -> None:
        """Record latency measurement for a component."""
        if component in self._latency_history:
            # Add to history
            history = self._latency_history[component]
            history.append(latency_ms)
            
            # Trim history if too large
            if len(history) > self._max_history_size:
                history.pop(0)
                
            # Update average
            avg_latency = sum(history) / len(history)
            
            if component == "vad":
                self.stats.avg_vad_latency_ms = avg_latency
            elif component == "asr":
                self.stats.avg_asr_latency_ms = avg_latency
            elif component == "ser":
                self.stats.avg_ser_latency_ms = avg_latency
            elif component == "tts":
                self.stats.avg_tts_latency_ms = avg_latency
            elif component == "total":
                self.stats.avg_total_latency_ms = avg_latency
                
            logger.debug(f"{component.upper()} latency: {latency_ms:.1f}ms (avg: {avg_latency:.1f}ms)")
            
    def _increment_error_count(self, component: str) -> None:
        """Increment error count for a component."""
        if component == "vad":
            self.stats.vad_errors += 1
        elif component == "asr":
            self.stats.asr_errors += 1
        elif component == "ser":
            self.stats.ser_errors += 1
        elif component == "tts":
            self.stats.tts_errors += 1
            
    def record_audio_chunk(self) -> None:
        """Record that an audio chunk was processed."""
        self.stats.audio_chunks_processed += 1
        
    def record_emotion_detection(self) -> None:
        """Record that an emotion was detected."""
        self.stats.emotions_detected += 1
        
    def record_tts_request(self) -> None:
        """Record that a TTS request was processed."""
        self.stats.tts_requests += 1
        
    def record_request(self) -> None:
        """Record that a request was processed."""
        self.stats.requests_processed += 1
        
    def check_performance_targets(self, profile: str) -> Dict[str, bool]:
        """Check if current performance meets targets."""
        results = {}
        
        # TTS first frame target
        if profile == "gpu":
            target = self.stats.target_tts_first_frame_gpu_ms
        else:
            target = self.stats.target_tts_first_frame_cpu_ms
            
        results["tts_first_frame_target"] = self.stats.avg_tts_latency_ms <= target
        
        # ASR partial latency target
        results["asr_partial_target"] = self.stats.avg_asr_latency_ms <= self.stats.target_asr_partial_latency_ms
        
        # SER latency target
        results["ser_target"] = self.stats.avg_ser_latency_ms <= self.stats.target_ser_latency_ms
        
        return results
        
    def get_performance_report(self, profile: str) -> Dict[str, Any]:
        """Get comprehensive performance report."""
        targets = self.check_performance_targets(profile)
        
        return {
            "stats": self.stats.__dict__,
            "targets_met": targets,
            "latency_percentiles": self._calculate_percentiles(),
            "error_rates": self._calculate_error_rates(),
            "profile": profile,
            "timestamp": int(time.time() * 1000)
        }
        
    def _calculate_percentiles(self) -> Dict[str, Dict[str, float]]:
        """Calculate latency percentiles for each component."""
        percentiles = {}
        
        for component, history in self._latency_history.items():
            if history:
                sorted_history = sorted(history)
                n = len(sorted_history)
                
                percentiles[component] = {
                    "p50": sorted_history[int(n * 0.5)] if n > 0 else 0.0,
                    "p90": sorted_history[int(n * 0.9)] if n > 0 else 0.0,
                    "p95": sorted_history[int(n * 0.95)] if n > 0 else 0.0,
                    "p99": sorted_history[int(n * 0.99)] if n > 0 else 0.0,
                }
            else:
                percentiles[component] = {"p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0}
                
        return percentiles
        
    def _calculate_error_rates(self) -> Dict[str, float]:
        """Calculate error rates for each component."""
        total_requests = max(self.stats.requests_processed, 1)
        
        return {
            "vad_error_rate": self.stats.vad_errors / total_requests,
            "asr_error_rate": self.stats.asr_errors / total_requests,
            "ser_error_rate": self.stats.ser_errors / total_requests,
            "tts_error_rate": self.stats.tts_errors / total_requests,
        }
        
    def reset_stats(self) -> None:
        """Reset all performance statistics."""
        self.stats = PerformanceStats()
        self._latency_history = {
            "vad": [],
            "asr": [],
            "ser": [], 
            "tts": [],
            "total": []
        }
        logger.info("Performance statistics reset")


# Global performance monitor instance
performance_monitor = PerformanceMonitor()
