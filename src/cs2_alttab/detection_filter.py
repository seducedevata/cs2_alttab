"""
Detection filter module for CS2 Audio Alt-Tab system.

This module provides the DetectionFilter class that prevents duplicate
triggers within a configurable time window and manages detection history
for robust sound recognition.
"""

import time
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta

from .models import AudioDetection

logger = logging.getLogger(__name__)


@dataclass
class DetectionRecord:
    """Record of a previous detection for filtering purposes."""
    sound_name: str
    timestamp: datetime
    confidence: float
    triggered_action: bool


@dataclass
class FilterConfig:
    """Configuration for detection filtering."""
    duplicate_window_ms: int = 2000  # 2-second window to prevent duplicates
    min_confidence_threshold: float = 0.8  # Minimum confidence to trigger
    max_detections_per_minute: int = 30  # Rate limiting
    enable_confidence_boost: bool = True  # Boost confidence for repeated detections
    confidence_boost_factor: float = 1.1  # Multiplier for confidence boost
    
    def validate(self) -> bool:
        """Validate filter configuration."""
        return (
            self.duplicate_window_ms > 0 and
            0.0 <= self.min_confidence_threshold <= 1.0 and
            self.max_detections_per_minute > 0 and
            self.confidence_boost_factor >= 1.0
        )


class DetectionFilter:
    """
    Filters audio detections to prevent duplicate triggers and false positives.
    
    This class maintains a history of recent detections and applies filtering
    rules to ensure that alt-tab actions are only triggered when appropriate.
    """
    
    def __init__(self, config: Optional[FilterConfig] = None):
        """
        Initialize the detection filter.
        
        Args:
            config: Filter configuration. Uses defaults if None.
        """
        self.config = config or FilterConfig()
        
        if not self.config.validate():
            raise ValueError("Invalid filter configuration")
        
        self.detection_history: List[DetectionRecord] = []
        self._last_cleanup_time = time.time()
        
        logger.info(f"DetectionFilter initialized with config: {self.config}")
    
    def should_trigger_action(self, detection: AudioDetection) -> bool:
        """
        Determine if a detection should trigger an alt-tab action.
        
        Args:
            detection: AudioDetection to evaluate
            
        Returns:
            True if action should be triggered, False otherwise
        """
        try:
            # Clean up old detections periodically
            self._cleanup_old_detections()
            
            # Apply confidence boost for repeated similar detections BEFORE threshold check
            if self.config.enable_confidence_boost:
                boosted_confidence = self._apply_confidence_boost(detection)
                if boosted_confidence != detection.confidence:
                    logger.debug(f"Applied confidence boost: {detection.confidence:.3f} -> {boosted_confidence:.3f}")
                    detection.confidence = boosted_confidence
            
            # Check confidence threshold (after potential boost)
            if detection.confidence < self.config.min_confidence_threshold:
                logger.debug(f"Detection '{detection.sound_name}' below confidence threshold: "
                           f"{detection.confidence:.3f} < {self.config.min_confidence_threshold}")
                return False
            
            # Check for recent duplicate detections
            if self._is_duplicate_detection(detection):
                logger.debug(f"Duplicate detection filtered: '{detection.sound_name}' "
                           f"within {self.config.duplicate_window_ms}ms window")
                return False
            
            # Check rate limiting
            if self._exceeds_rate_limit():
                logger.warning("Detection rate limit exceeded, filtering detection")
                return False
            
            # Record this detection
            self._record_detection(detection)
            
            logger.info(f"Detection approved for action: '{detection.sound_name}' "
                       f"confidence={detection.confidence:.3f}")
            return True
            
        except Exception as e:
            logger.error(f"Error in detection filtering: {e}")
            return False
    
    def _is_duplicate_detection(self, detection: AudioDetection) -> bool:
        """
        Check if detection is a duplicate within the time window.
        
        Args:
            detection: AudioDetection to check
            
        Returns:
            True if this is a duplicate detection, False otherwise
        """
        current_time = detection.timestamp
        window_start = current_time - timedelta(milliseconds=self.config.duplicate_window_ms)
        
        # Check for recent detections of the same sound
        for record in self.detection_history:
            if (record.sound_name == detection.sound_name and 
                record.timestamp >= window_start and
                record.triggered_action):  # Only consider detections that triggered actions
                return True
        
        return False
    
    def _exceeds_rate_limit(self) -> bool:
        """
        Check if detection rate limit is exceeded.
        
        Returns:
            True if rate limit is exceeded, False otherwise
        """
        current_time = datetime.now()
        one_minute_ago = current_time - timedelta(minutes=1)
        
        # Count detections in the last minute that triggered actions
        recent_actions = sum(
            1 for record in self.detection_history
            if record.timestamp >= one_minute_ago and record.triggered_action
        )
        
        return recent_actions >= self.config.max_detections_per_minute
    
    def _apply_confidence_boost(self, detection: AudioDetection) -> float:
        """
        Apply confidence boost for repeated similar detections.
        
        Args:
            detection: AudioDetection to potentially boost
            
        Returns:
            Boosted confidence value
        """
        current_time = detection.timestamp
        boost_window = current_time - timedelta(seconds=10)  # Look back 10 seconds
        
        # Count similar detections in boost window
        similar_count = sum(
            1 for record in self.detection_history
            if (record.sound_name == detection.sound_name and 
                record.timestamp >= boost_window and
                record.confidence >= self.config.min_confidence_threshold * 0.8)  # 80% of threshold
        )
        
        if similar_count > 0:
            # Apply boost based on number of similar detections
            boost_multiplier = min(
                self.config.confidence_boost_factor ** similar_count,
                1.5  # Cap boost at 50%
            )
            boosted_confidence = min(detection.confidence * boost_multiplier, 1.0)
            return boosted_confidence
        
        return detection.confidence
    
    def _record_detection(self, detection: AudioDetection) -> None:
        """
        Record a detection in the history.
        
        Args:
            detection: AudioDetection to record
        """
        record = DetectionRecord(
            sound_name=detection.sound_name,
            timestamp=detection.timestamp,
            confidence=detection.confidence,
            triggered_action=True  # Will be set to True since this passed filtering
        )
        
        self.detection_history.append(record)
        
        # Keep history size manageable
        max_history_size = 1000
        if len(self.detection_history) >= max_history_size:
            # Remove oldest 20% of records
            remove_count = max_history_size // 5
            self.detection_history = self.detection_history[remove_count:]
            logger.debug(f"Trimmed detection history, removed {remove_count} old records")
    
    def _cleanup_old_detections(self, force: bool = False) -> None:
        """Clean up old detections from history to prevent memory growth."""
        current_time = time.time()
        
        # Only cleanup every 30 seconds to avoid overhead (unless forced)
        if not force and current_time - self._last_cleanup_time < 30:
            return
        
        self._last_cleanup_time = current_time
        
        # Remove detections older than 5 minutes
        cutoff_time = datetime.now() - timedelta(minutes=5)
        initial_count = len(self.detection_history)
        
        self.detection_history = [
            record for record in self.detection_history
            if record.timestamp >= cutoff_time
        ]
        
        removed_count = initial_count - len(self.detection_history)
        if removed_count > 0:
            logger.debug(f"Cleaned up {removed_count} old detection records")
    
    def get_recent_detections(self, minutes: int = 5) -> List[DetectionRecord]:
        """
        Get recent detections within the specified time window.
        
        Args:
            minutes: Number of minutes to look back
            
        Returns:
            List of recent detection records
        """
        cutoff_time = datetime.now() - timedelta(minutes=minutes)
        
        return [
            record for record in self.detection_history
            if record.timestamp >= cutoff_time
        ]
    
    def get_detection_stats(self) -> Dict[str, int]:
        """
        Get statistics about recent detections.
        
        Returns:
            Dictionary containing detection statistics
        """
        recent_detections = self.get_recent_detections(minutes=5)
        
        # Count by sound name
        sound_counts = {}
        action_count = 0
        
        for record in recent_detections:
            sound_counts[record.sound_name] = sound_counts.get(record.sound_name, 0) + 1
            if record.triggered_action:
                action_count += 1
        
        return {
            'total_detections': len(recent_detections),
            'triggered_actions': action_count,
            'filtered_detections': len(recent_detections) - action_count,
            'sound_counts': sound_counts,
            'history_size': len(self.detection_history)
        }
    
    def reset_history(self) -> None:
        """Clear all detection history."""
        self.detection_history.clear()
        logger.info("Detection history cleared")
    
    def update_config(self, new_config: FilterConfig) -> bool:
        """
        Update filter configuration.
        
        Args:
            new_config: New configuration to apply
            
        Returns:
            True if config updated successfully, False otherwise
        """
        if not new_config.validate():
            logger.error("Invalid filter configuration provided")
            return False
        
        self.config = new_config
        logger.info(f"Updated filter configuration: {self.config}")
        return True
    
    def is_sound_recently_detected(self, sound_name: str, minutes: int = 1) -> bool:
        """
        Check if a specific sound was recently detected.
        
        Args:
            sound_name: Name of sound to check
            minutes: Number of minutes to look back
            
        Returns:
            True if sound was recently detected, False otherwise
        """
        cutoff_time = datetime.now() - timedelta(minutes=minutes)
        
        return any(
            record.sound_name == sound_name and record.timestamp >= cutoff_time
            for record in self.detection_history
        )
    
    def get_last_detection_time(self, sound_name: str) -> Optional[datetime]:
        """
        Get the timestamp of the last detection for a specific sound.
        
        Args:
            sound_name: Name of sound to check
            
        Returns:
            Timestamp of last detection, or None if never detected
        """
        matching_records = [
            record for record in self.detection_history
            if record.sound_name == sound_name
        ]
        
        if matching_records:
            # Return the most recent detection
            return max(record.timestamp for record in matching_records)
        
        return None