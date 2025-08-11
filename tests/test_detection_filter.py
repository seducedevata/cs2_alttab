"""
Unit tests for detection filter module.

Tests the DetectionFilter class for preventing duplicate triggers
and managing detection history for robust sound recognition.
"""

import pytest
import numpy as np
from datetime import datetime, timedelta
from unittest.mock import patch

from src.cs2_alttab.detection_filter import (
    DetectionFilter, FilterConfig, DetectionRecord
)
from src.cs2_alttab.models import AudioDetection


class TestFilterConfig:
    """Test FilterConfig dataclass."""
    
    def test_default_config_valid(self):
        """Test that default configuration is valid."""
        config = FilterConfig()
        assert config.validate()
    
    def test_invalid_duplicate_window(self):
        """Test validation with invalid duplicate window."""
        config = FilterConfig(duplicate_window_ms=0)
        assert not config.validate()
        
        config = FilterConfig(duplicate_window_ms=-1000)
        assert not config.validate()
    
    def test_invalid_confidence_threshold(self):
        """Test validation with invalid confidence threshold."""
        config = FilterConfig(min_confidence_threshold=-0.1)
        assert not config.validate()
        
        config = FilterConfig(min_confidence_threshold=1.5)
        assert not config.validate()
    
    def test_invalid_max_detections(self):
        """Test validation with invalid max detections per minute."""
        config = FilterConfig(max_detections_per_minute=0)
        assert not config.validate()
        
        config = FilterConfig(max_detections_per_minute=-10)
        assert not config.validate()
    
    def test_invalid_confidence_boost_factor(self):
        """Test validation with invalid confidence boost factor."""
        config = FilterConfig(confidence_boost_factor=0.5)
        assert not config.validate()
        
        config = FilterConfig(confidence_boost_factor=0.0)
        assert not config.validate()
    
    def test_valid_custom_config(self):
        """Test validation with valid custom configuration."""
        config = FilterConfig(
            duplicate_window_ms=3000,
            min_confidence_threshold=0.9,
            max_detections_per_minute=20,
            confidence_boost_factor=1.2
        )
        assert config.validate()


class TestDetectionFilter:
    """Test DetectionFilter class."""
    
    @pytest.fixture
    def detection_filter(self):
        """Create DetectionFilter instance for testing."""
        config = FilterConfig(
            duplicate_window_ms=2000,
            min_confidence_threshold=0.8,
            max_detections_per_minute=30
        )
        return DetectionFilter(config)
    
    @pytest.fixture
    def sample_detection(self):
        """Create sample AudioDetection for testing."""
        return AudioDetection(
            sound_name="test_sound",
            confidence=0.85,
            timestamp=datetime.now(),
            audio_chunk=np.random.random(1000),
            triggered_action=False
        )
    
    def test_initialization_default_config(self):
        """Test filter initialization with default config."""
        filter_obj = DetectionFilter()
        
        assert filter_obj.config is not None
        assert filter_obj.config.validate()
        assert len(filter_obj.detection_history) == 0
    
    def test_initialization_custom_config(self):
        """Test filter initialization with custom config."""
        config = FilterConfig(duplicate_window_ms=3000)
        filter_obj = DetectionFilter(config)
        
        assert filter_obj.config == config
        assert filter_obj.config.duplicate_window_ms == 3000
    
    def test_initialization_invalid_config(self):
        """Test filter initialization with invalid config."""
        config = FilterConfig(duplicate_window_ms=0)
        
        with pytest.raises(ValueError, match="Invalid filter configuration"):
            DetectionFilter(config)
    
    def test_should_trigger_action_above_threshold(self, detection_filter, sample_detection):
        """Test triggering action for detection above confidence threshold."""
        sample_detection.confidence = 0.9  # Above threshold
        
        result = detection_filter.should_trigger_action(sample_detection)
        
        assert result is True
        assert len(detection_filter.detection_history) == 1
        assert detection_filter.detection_history[0].sound_name == sample_detection.sound_name
    
    def test_should_trigger_action_below_threshold(self, detection_filter, sample_detection):
        """Test not triggering action for detection below confidence threshold."""
        sample_detection.confidence = 0.7  # Below threshold (0.8)
        
        result = detection_filter.should_trigger_action(sample_detection)
        
        assert result is False
        assert len(detection_filter.detection_history) == 0
    
    def test_duplicate_detection_filtering(self, detection_filter, sample_detection):
        """Test filtering of duplicate detections within time window."""
        # First detection should pass
        result1 = detection_filter.should_trigger_action(sample_detection)
        assert result1 is True
        
        # Second detection of same sound within window should be filtered
        duplicate_detection = AudioDetection(
            sound_name=sample_detection.sound_name,
            confidence=0.9,
            timestamp=datetime.now(),  # Same time (within window)
            audio_chunk=np.random.random(1000),
            triggered_action=False
        )
        
        result2 = detection_filter.should_trigger_action(duplicate_detection)
        assert result2 is False
        assert len(detection_filter.detection_history) == 1  # Only first detection recorded
    
    def test_duplicate_detection_after_window(self, detection_filter, sample_detection):
        """Test allowing detection after duplicate window expires."""
        # First detection
        result1 = detection_filter.should_trigger_action(sample_detection)
        assert result1 is True
        
        # Second detection after window expires
        future_detection = AudioDetection(
            sound_name=sample_detection.sound_name,
            confidence=0.9,
            timestamp=datetime.now() + timedelta(milliseconds=2500),  # After 2s window
            audio_chunk=np.random.random(1000),
            triggered_action=False
        )
        
        result2 = detection_filter.should_trigger_action(future_detection)
        assert result2 is True
        assert len(detection_filter.detection_history) == 2
    
    def test_different_sounds_not_filtered(self, detection_filter, sample_detection):
        """Test that different sounds are not filtered as duplicates."""
        # First detection
        result1 = detection_filter.should_trigger_action(sample_detection)
        assert result1 is True
        
        # Different sound should not be filtered
        different_detection = AudioDetection(
            sound_name="different_sound",
            confidence=0.9,
            timestamp=datetime.now(),
            audio_chunk=np.random.random(1000),
            triggered_action=False
        )
        
        result2 = detection_filter.should_trigger_action(different_detection)
        assert result2 is True
        assert len(detection_filter.detection_history) == 2
    
    def test_rate_limiting(self, detection_filter):
        """Test rate limiting functionality."""
        detection_filter.config.max_detections_per_minute = 2  # Low limit for testing
        
        # Create detections with different names to avoid duplicate filtering
        detections = []
        for i in range(3):
            detection = AudioDetection(
                sound_name=f"sound_{i}",
                confidence=0.9,
                timestamp=datetime.now(),
                audio_chunk=np.random.random(1000),
                triggered_action=False
            )
            detections.append(detection)
        
        # First two should pass
        assert detection_filter.should_trigger_action(detections[0]) is True
        assert detection_filter.should_trigger_action(detections[1]) is True
        
        # Third should be rate limited
        assert detection_filter.should_trigger_action(detections[2]) is False
        assert len(detection_filter.detection_history) == 2
    
    def test_confidence_boost_disabled(self, detection_filter, sample_detection):
        """Test behavior when confidence boost is disabled."""
        detection_filter.config.enable_confidence_boost = False
        original_confidence = sample_detection.confidence
        
        result = detection_filter.should_trigger_action(sample_detection)
        
        assert result is True
        assert sample_detection.confidence == original_confidence  # Should not change
    
    def test_confidence_boost_enabled(self, detection_filter):
        """Test confidence boost for repeated similar detections."""
        detection_filter.config.enable_confidence_boost = True
        detection_filter.config.confidence_boost_factor = 1.1
        
        # Add some history for the same sound
        past_time = datetime.now() - timedelta(seconds=5)
        detection_filter.detection_history.append(DetectionRecord(
            sound_name="test_sound",
            timestamp=past_time,
            confidence=0.8,
            triggered_action=True
        ))
        
        # New detection should get boosted confidence
        detection = AudioDetection(
            sound_name="test_sound",
            confidence=0.8,
            timestamp=datetime.now(),
            audio_chunk=np.random.random(1000),
            triggered_action=False
        )
        
        result = detection_filter.should_trigger_action(detection)
        
        assert result is True
        assert detection.confidence > 0.8  # Should be boosted
    
    def test_confidence_boost_capped(self, detection_filter):
        """Test that confidence boost is capped at maximum value."""
        detection_filter.config.enable_confidence_boost = True
        detection_filter.config.confidence_boost_factor = 2.0  # High boost
        detection_filter.config.max_detections_per_minute = 100  # High limit to avoid rate limiting
        
        # Add multiple history entries with different timestamps to avoid duplicate filtering
        for i in range(5):
            past_time = datetime.now() - timedelta(seconds=i+10)  # Spread out more
            detection_filter.detection_history.append(DetectionRecord(
                sound_name="test_sound",
                timestamp=past_time,
                confidence=0.8,
                triggered_action=False  # Don't count as triggered to avoid duplicate filtering
            ))
        
        detection = AudioDetection(
            sound_name="test_sound",
            confidence=0.8,
            timestamp=datetime.now(),
            audio_chunk=np.random.random(1000),
            triggered_action=False
        )
        
        result = detection_filter.should_trigger_action(detection)
        
        assert result is True
        assert detection.confidence <= 1.0  # Should not exceed 1.0
    
    def test_get_recent_detections(self, detection_filter):
        """Test getting recent detections."""
        # Add some detections with different timestamps
        now = datetime.now()
        
        # Recent detection (within 5 minutes)
        recent_record = DetectionRecord(
            sound_name="recent_sound",
            timestamp=now - timedelta(minutes=2),
            confidence=0.8,
            triggered_action=True
        )
        detection_filter.detection_history.append(recent_record)
        
        # Old detection (older than 5 minutes)
        old_record = DetectionRecord(
            sound_name="old_sound",
            timestamp=now - timedelta(minutes=10),
            confidence=0.8,
            triggered_action=True
        )
        detection_filter.detection_history.append(old_record)
        
        recent_detections = detection_filter.get_recent_detections(minutes=5)
        
        assert len(recent_detections) == 1
        assert recent_detections[0].sound_name == "recent_sound"
    
    def test_get_detection_stats(self, detection_filter):
        """Test getting detection statistics."""
        # Add some test data
        now = datetime.now()
        
        records = [
            DetectionRecord("sound1", now - timedelta(minutes=1), 0.8, True),
            DetectionRecord("sound1", now - timedelta(minutes=2), 0.7, False),
            DetectionRecord("sound2", now - timedelta(minutes=1), 0.9, True),
        ]
        
        detection_filter.detection_history.extend(records)
        
        stats = detection_filter.get_detection_stats()
        
        assert stats['total_detections'] == 3
        assert stats['triggered_actions'] == 2
        assert stats['filtered_detections'] == 1
        assert stats['sound_counts']['sound1'] == 2
        assert stats['sound_counts']['sound2'] == 1
        assert stats['history_size'] == 3
    
    def test_reset_history(self, detection_filter):
        """Test resetting detection history."""
        # Add some history
        record = DetectionRecord("test", datetime.now(), 0.8, True)
        detection_filter.detection_history.append(record)
        
        assert len(detection_filter.detection_history) == 1
        
        detection_filter.reset_history()
        
        assert len(detection_filter.detection_history) == 0
    
    def test_update_config_valid(self, detection_filter):
        """Test updating configuration with valid config."""
        new_config = FilterConfig(duplicate_window_ms=3000)
        
        result = detection_filter.update_config(new_config)
        
        assert result is True
        assert detection_filter.config == new_config
    
    def test_update_config_invalid(self, detection_filter):
        """Test updating configuration with invalid config."""
        invalid_config = FilterConfig(duplicate_window_ms=0)
        
        result = detection_filter.update_config(invalid_config)
        
        assert result is False
        # Original config should remain unchanged
        assert detection_filter.config.duplicate_window_ms != 0
    
    def test_is_sound_recently_detected(self, detection_filter):
        """Test checking if sound was recently detected."""
        # Add a recent detection
        recent_record = DetectionRecord(
            sound_name="test_sound",
            timestamp=datetime.now() - timedelta(seconds=30),
            confidence=0.8,
            triggered_action=True
        )
        detection_filter.detection_history.append(recent_record)
        
        # Add an old detection
        old_record = DetectionRecord(
            sound_name="old_sound",
            timestamp=datetime.now() - timedelta(minutes=5),
            confidence=0.8,
            triggered_action=True
        )
        detection_filter.detection_history.append(old_record)
        
        # Test recent detection
        assert detection_filter.is_sound_recently_detected("test_sound", minutes=1) is True
        
        # Test old detection
        assert detection_filter.is_sound_recently_detected("old_sound", minutes=1) is False
        
        # Test non-existent sound
        assert detection_filter.is_sound_recently_detected("nonexistent", minutes=1) is False
    
    def test_get_last_detection_time(self, detection_filter):
        """Test getting last detection time for a sound."""
        now = datetime.now()
        
        # Add multiple detections for same sound
        times = [
            now - timedelta(minutes=5),
            now - timedelta(minutes=3),
            now - timedelta(minutes=1)  # Most recent
        ]
        
        for time in times:
            record = DetectionRecord("test_sound", time, 0.8, True)
            detection_filter.detection_history.append(record)
        
        last_time = detection_filter.get_last_detection_time("test_sound")
        
        assert last_time == times[2]  # Should return most recent time
        
        # Test non-existent sound
        assert detection_filter.get_last_detection_time("nonexistent") is None
    
    def test_cleanup_old_detections(self, detection_filter):
        """Test cleanup of old detections."""
        now = datetime.now()
        
        # Add old detection (older than 5 minutes)
        old_record = DetectionRecord(
            sound_name="old_sound",
            timestamp=now - timedelta(minutes=10),
            confidence=0.8,
            triggered_action=True
        )
        detection_filter.detection_history.append(old_record)
        
        # Add recent detection
        recent_record = DetectionRecord(
            sound_name="recent_sound",
            timestamp=now - timedelta(minutes=1),
            confidence=0.8,
            triggered_action=True
        )
        detection_filter.detection_history.append(recent_record)
        
        # Force cleanup
        detection_filter._cleanup_old_detections(force=True)
        
        # Only recent detection should remain
        assert len(detection_filter.detection_history) == 1
        assert detection_filter.detection_history[0].sound_name == "recent_sound"
    
    def test_cleanup_frequency_limiting(self, detection_filter):
        """Test that cleanup only runs periodically."""
        # Add old detection
        old_record = DetectionRecord(
            sound_name="old_sound",
            timestamp=datetime.now() - timedelta(minutes=10),
            confidence=0.8,
            triggered_action=True
        )
        detection_filter.detection_history.append(old_record)
        
        # First cleanup should run when forced
        detection_filter._cleanup_old_detections(force=True)
        assert len(detection_filter.detection_history) == 0
        
        # Add another old detection
        detection_filter.detection_history.append(old_record)
        
        # Second cleanup immediately should not run (frequency limited)
        detection_filter._cleanup_old_detections(force=False)
        assert len(detection_filter.detection_history) == 1  # Should still be there
    
    def test_history_size_management(self, detection_filter):
        """Test that detection history size is managed."""
        # Disable rate limiting for this test
        detection_filter.config.max_detections_per_minute = 10000
        
        # Add many detections to trigger size management
        for i in range(1200):  # More than max_history_size (1000)
            record = DetectionRecord(
                sound_name=f"sound_{i}",
                timestamp=datetime.now(),
                confidence=0.8,
                triggered_action=True
            )
            detection_filter.detection_history.append(record)
        
        # Trigger size management by adding one more detection that will pass all filters
        sample_detection = AudioDetection(
            sound_name="trigger_cleanup",
            confidence=0.9,
            timestamp=datetime.now(),
            audio_chunk=np.random.random(1000),
            triggered_action=False
        )
        
        # This should trigger the size management in _record_detection
        result = detection_filter.should_trigger_action(sample_detection)
        
        # The detection should pass (high confidence, no duplicates, no rate limit)
        # and history should be trimmed (from 1200 to ~800 + 1 new = ~801)
        assert result is True
        assert len(detection_filter.detection_history) < 1200  # Should be significantly reduced
        assert len(detection_filter.detection_history) > 800   # But not too much
    
    def test_error_handling_in_should_trigger_action(self, detection_filter, sample_detection):
        """Test error handling in should_trigger_action method."""
        # Mock a method to raise an exception
        with patch.object(detection_filter, '_is_duplicate_detection', side_effect=Exception("Test error")):
            result = detection_filter.should_trigger_action(sample_detection)
            
            # Should return False on error
            assert result is False
    
    def test_only_triggered_actions_count_as_duplicates(self, detection_filter):
        """Test that only detections that triggered actions count as duplicates."""
        # Add a detection that didn't trigger action
        non_triggered_record = DetectionRecord(
            sound_name="test_sound",
            timestamp=datetime.now(),
            confidence=0.8,
            triggered_action=False  # This didn't trigger action
        )
        detection_filter.detection_history.append(non_triggered_record)
        
        # New detection of same sound should not be considered duplicate
        new_detection = AudioDetection(
            sound_name="test_sound",
            confidence=0.9,
            timestamp=datetime.now(),
            audio_chunk=np.random.random(1000),
            triggered_action=False
        )
        
        result = detection_filter.should_trigger_action(new_detection)
        
        # Should pass because previous detection didn't trigger action
        assert result is True