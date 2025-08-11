"""
Unit tests for sound recognition engine.

Tests the SoundRecognitionEngine class and its integration with
detection filtering, template matching, and audio processing.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime, timedelta

from src.cs2_alttab.sound_recognition import (
    SoundRecognitionEngine, RecognitionConfig
)
from src.cs2_alttab.detection_filter import DetectionFilter, FilterConfig
from src.cs2_alttab.models import AudioDetection, SoundTemplate


class TestRecognitionConfig:
    """Test RecognitionConfig dataclass."""
    
    def test_default_config_valid(self):
        """Test that default configuration is valid."""
        config = RecognitionConfig()
        assert config.validate()
    
    def test_invalid_chunk_size(self):
        """Test validation with invalid chunk size."""
        config = RecognitionConfig(chunk_size_ms=0)
        assert not config.validate()
        
        config = RecognitionConfig(chunk_size_ms=-100)
        assert not config.validate()
    
    def test_invalid_overlap(self):
        """Test validation with invalid overlap."""
        config = RecognitionConfig(overlap_ms=-10)
        assert not config.validate()
        
        # Overlap >= chunk_size should be invalid
        config = RecognitionConfig(chunk_size_ms=100, overlap_ms=100)
        assert not config.validate()
        
        config = RecognitionConfig(chunk_size_ms=100, overlap_ms=150)
        assert not config.validate()
    
    def test_invalid_processing_time(self):
        """Test validation with invalid processing time."""
        config = RecognitionConfig(max_processing_time_ms=0)
        assert not config.validate()
        
        config = RecognitionConfig(max_processing_time_ms=-50)
        assert not config.validate()
    
    def test_invalid_consecutive_detections(self):
        """Test validation with invalid consecutive detections."""
        config = RecognitionConfig(require_consecutive_detections=0)
        assert not config.validate()
        
        config = RecognitionConfig(require_consecutive_detections=-1)
        assert not config.validate()
    
    def test_valid_custom_config(self):
        """Test validation with valid custom configuration."""
        config = RecognitionConfig(
            chunk_size_ms=200,
            overlap_ms=50,
            max_processing_time_ms=100,
            require_consecutive_detections=2
        )
        assert config.validate()


class TestSoundRecognitionEngine:
    """Test SoundRecognitionEngine class."""
    
    @pytest.fixture
    def recognition_engine(self):
        """Create SoundRecognitionEngine instance for testing."""
        config = RecognitionConfig(
            chunk_size_ms=100,
            overlap_ms=25,
            require_consecutive_detections=1
        )
        return SoundRecognitionEngine(config)
    
    @pytest.fixture
    def sample_audio_chunk(self):
        """Generate sample audio chunk for testing."""
        return np.random.random(2205) * 0.8  # ~100ms at 22050 Hz
    
    @pytest.fixture
    def mock_detection(self):
        """Create mock AudioDetection for testing."""
        return AudioDetection(
            sound_name="test_sound",
            confidence=0.85,
            timestamp=datetime.now(),
            audio_chunk=np.random.random(1000),
            triggered_action=False
        )
    
    def test_initialization_default_config(self):
        """Test engine initialization with default config."""
        engine = SoundRecognitionEngine()
        
        assert engine.config is not None
        assert engine.config.validate()
        assert engine.feature_extractor is not None
        assert engine.sound_matcher is not None
        assert engine.template_database is not None
        assert engine.detection_filter is not None
        assert len(engine.consecutive_detections) == 0
        assert len(engine.detection_callbacks) == 0
        assert not engine.is_processing
    
    def test_initialization_custom_config(self):
        """Test engine initialization with custom config."""
        config = RecognitionConfig(chunk_size_ms=200)
        engine = SoundRecognitionEngine(config)
        
        assert engine.config == config
        assert engine.config.chunk_size_ms == 200
    
    def test_initialization_invalid_config(self):
        """Test engine initialization with invalid config."""
        config = RecognitionConfig(chunk_size_ms=0)
        
        with pytest.raises(ValueError, match="Invalid recognition configuration"):
            SoundRecognitionEngine(config)
    
    @patch('src.cs2_alttab.sound_recognition.TemplateDatabase')
    def test_initialize_templates_success(self, mock_template_db_class, recognition_engine):
        """Test successful template initialization."""
        # Mock template database
        mock_db = Mock()
        mock_db.load_default_templates.return_value = True
        mock_db.list_templates.return_value = ["sound1", "sound2"]
        mock_db.get_template.side_effect = lambda name: SoundTemplate(
            name=name,
            audio_features=np.random.random((44, 10)),
            sample_rate=22050,
            duration_ms=1000,
            is_custom=False
        )
        recognition_engine.template_database = mock_db
        
        # Mock sound matcher
        recognition_engine.sound_matcher.add_template = Mock(return_value=True)
        
        result = recognition_engine.initialize_templates()
        
        assert result is True
        mock_db.load_default_templates.assert_called_once()
        assert recognition_engine.sound_matcher.add_template.call_count == 2
    
    @patch('src.cs2_alttab.sound_recognition.TemplateDatabase')
    def test_initialize_templates_failure(self, mock_template_db_class, recognition_engine):
        """Test failed template initialization."""
        # Mock template database to fail loading
        mock_db = Mock()
        mock_db.load_default_templates.return_value = False
        recognition_engine.template_database = mock_db
        
        result = recognition_engine.initialize_templates()
        
        assert result is False
        mock_db.load_default_templates.assert_called_once()
    
    def test_add_custom_template_success(self, recognition_engine):
        """Test successful custom template addition."""
        audio_data = np.random.random(22050)  # 1 second of audio
        
        # Mock template database
        recognition_engine.template_database.add_custom_template = Mock(return_value=True)
        recognition_engine.template_database.get_template = Mock(return_value=SoundTemplate(
            name="custom_sound",
            audio_features=np.random.random((44, 100)),
            sample_rate=22050,
            duration_ms=1000,
            is_custom=True
        ))
        
        # Mock sound matcher
        recognition_engine.sound_matcher.add_template = Mock(return_value=True)
        
        result = recognition_engine.add_custom_template("custom_sound", audio_data, 22050)
        
        assert result is True
        recognition_engine.template_database.add_custom_template.assert_called_once_with(
            "custom_sound", audio_data, 22050, None
        )
        recognition_engine.sound_matcher.add_template.assert_called_once()
    
    def test_add_custom_template_failure(self, recognition_engine):
        """Test failed custom template addition."""
        audio_data = np.random.random(22050)
        
        # Mock template database to fail
        recognition_engine.template_database.add_custom_template = Mock(return_value=False)
        
        result = recognition_engine.add_custom_template("custom_sound", audio_data, 22050)
        
        assert result is False
    
    def test_remove_template_success(self, recognition_engine):
        """Test successful template removal."""
        # Mock components
        recognition_engine.sound_matcher.remove_template = Mock(return_value=True)
        recognition_engine.template_database.remove_template = Mock(return_value=True)
        
        result = recognition_engine.remove_template("test_sound")
        
        assert result is True
        recognition_engine.sound_matcher.remove_template.assert_called_once_with("test_sound")
        recognition_engine.template_database.remove_template.assert_called_once_with("test_sound")
    
    def test_remove_template_not_found(self, recognition_engine):
        """Test template removal when template not found."""
        # Mock components to return False
        recognition_engine.sound_matcher.remove_template = Mock(return_value=False)
        recognition_engine.template_database.remove_template = Mock(return_value=False)
        
        result = recognition_engine.remove_template("nonexistent")
        
        assert result is False
    
    def test_process_audio_chunk_no_detection(self, recognition_engine, sample_audio_chunk):
        """Test processing audio chunk with no detection."""
        # Mock sound matcher to return no detection
        recognition_engine.sound_matcher.detect_sound = Mock(return_value=None)
        
        detections = recognition_engine.process_audio_chunk(sample_audio_chunk)
        
        assert detections == []
        assert not recognition_engine.is_processing
    
    def test_process_audio_chunk_with_detection(self, recognition_engine, sample_audio_chunk, mock_detection):
        """Test processing audio chunk with successful detection."""
        # Mock sound matcher to return detection
        recognition_engine.sound_matcher.detect_sound = Mock(return_value=mock_detection)
        
        # Mock detection filter to approve detection
        recognition_engine.detection_filter.should_trigger_action = Mock(return_value=True)
        
        detections = recognition_engine.process_audio_chunk(sample_audio_chunk)
        
        assert len(detections) == 1
        assert detections[0] == mock_detection
        assert detections[0].triggered_action is True
        assert not recognition_engine.is_processing
    
    def test_process_audio_chunk_filtered_detection(self, recognition_engine, sample_audio_chunk, mock_detection):
        """Test processing audio chunk with filtered detection."""
        # Mock sound matcher to return detection
        recognition_engine.sound_matcher.detect_sound = Mock(return_value=mock_detection)
        
        # Mock detection filter to reject detection
        recognition_engine.detection_filter.should_trigger_action = Mock(return_value=False)
        
        detections = recognition_engine.process_audio_chunk(sample_audio_chunk)
        
        assert detections == []
        assert not recognition_engine.is_processing
    
    def test_process_audio_chunk_already_processing(self, recognition_engine, sample_audio_chunk):
        """Test processing audio chunk when already processing."""
        recognition_engine.is_processing = True
        
        detections = recognition_engine.process_audio_chunk(sample_audio_chunk)
        
        assert detections == []
        assert recognition_engine.is_processing  # Should remain True
    
    def test_process_audio_stream(self, recognition_engine):
        """Test processing multiple audio chunks as stream."""
        chunks = [np.random.random(1000) for _ in range(3)]
        
        # Mock process_audio_chunk to return different results
        mock_detections = [
            [],  # No detection in first chunk
            [Mock()],  # One detection in second chunk
            []   # No detection in third chunk
        ]
        
        with patch.object(recognition_engine, 'process_audio_chunk', side_effect=mock_detections):
            all_detections = recognition_engine.process_audio_stream(chunks)
        
        assert len(all_detections) == 1  # Only one detection total
    
    def test_consecutive_detection_requirement_single(self, recognition_engine, mock_detection):
        """Test consecutive detection requirement with single detection needed."""
        recognition_engine.config.require_consecutive_detections = 1
        
        result = recognition_engine._check_consecutive_detection(mock_detection)
        
        assert result is True
        assert recognition_engine.consecutive_detections[mock_detection.sound_name] == 1
    
    def test_consecutive_detection_requirement_multiple(self, recognition_engine, mock_detection):
        """Test consecutive detection requirement with multiple detections needed."""
        recognition_engine.config.require_consecutive_detections = 3
        
        # First detection - should not meet requirement
        result1 = recognition_engine._check_consecutive_detection(mock_detection)
        assert result1 is False
        assert recognition_engine.consecutive_detections[mock_detection.sound_name] == 1
        
        # Second detection - should not meet requirement
        result2 = recognition_engine._check_consecutive_detection(mock_detection)
        assert result2 is False
        assert recognition_engine.consecutive_detections[mock_detection.sound_name] == 2
        
        # Third detection - should meet requirement
        result3 = recognition_engine._check_consecutive_detection(mock_detection)
        assert result3 is True
        assert recognition_engine.consecutive_detections[mock_detection.sound_name] == 3
    
    def test_consecutive_detection_reset_on_different_sound(self, recognition_engine):
        """Test that consecutive detection count resets for different sounds."""
        recognition_engine.config.require_consecutive_detections = 2
        
        detection1 = AudioDetection(
            sound_name="sound1",
            confidence=0.8,
            timestamp=datetime.now(),
            audio_chunk=np.random.random(1000),
            triggered_action=False
        )
        
        detection2 = AudioDetection(
            sound_name="sound2",
            confidence=0.8,
            timestamp=datetime.now(),
            audio_chunk=np.random.random(1000),
            triggered_action=False
        )
        
        # First detection of sound1
        recognition_engine._check_consecutive_detection(detection1)
        assert recognition_engine.consecutive_detections["sound1"] == 1
        
        # Detection of sound2 should reset sound1 count
        recognition_engine._check_consecutive_detection(detection2)
        assert recognition_engine.consecutive_detections["sound1"] == 0
        assert recognition_engine.consecutive_detections["sound2"] == 1
    
    def test_detection_callbacks(self, recognition_engine, mock_detection):
        """Test detection callback registration and notification."""
        callback_called = []
        
        def test_callback(detection):
            callback_called.append(detection)
        
        # Register callback
        recognition_engine.register_detection_callback(test_callback)
        assert len(recognition_engine.detection_callbacks) == 1
        
        # Notify callbacks
        recognition_engine._notify_detection_callbacks(mock_detection)
        
        assert len(callback_called) == 1
        assert callback_called[0] == mock_detection
        
        # Unregister callback
        result = recognition_engine.unregister_detection_callback(test_callback)
        assert result is True
        assert len(recognition_engine.detection_callbacks) == 0
    
    def test_detection_callback_error_handling(self, recognition_engine, mock_detection):
        """Test error handling in detection callbacks."""
        def failing_callback(detection):
            raise Exception("Callback error")
        
        recognition_engine.register_detection_callback(failing_callback)
        
        # Should not raise exception
        recognition_engine._notify_detection_callbacks(mock_detection)
    
    def test_unregister_nonexistent_callback(self, recognition_engine):
        """Test unregistering a callback that doesn't exist."""
        def dummy_callback(detection):
            pass
        
        result = recognition_engine.unregister_detection_callback(dummy_callback)
        assert result is False
    
    def test_get_template_list(self, recognition_engine):
        """Test getting template list."""
        expected_templates = ["sound1", "sound2", "sound3"]
        recognition_engine.template_database.list_templates = Mock(return_value=expected_templates)
        
        templates = recognition_engine.get_template_list()
        
        assert templates == expected_templates
    
    def test_get_recognition_stats(self, recognition_engine):
        """Test getting recognition statistics."""
        # Mock component stats
        recognition_engine.template_database.get_template_count = Mock(return_value=5)
        recognition_engine.template_database.list_default_templates = Mock(return_value=["s1", "s2"])
        recognition_engine.template_database.list_custom_templates = Mock(return_value=["c1"])
        recognition_engine.template_database.list_templates = Mock(return_value=["s1", "s2", "c1"])
        recognition_engine.sound_matcher.get_matching_stats = Mock(return_value={"test": "data"})
        recognition_engine.detection_filter.get_detection_stats = Mock(return_value={"filter": "data"})
        
        stats = recognition_engine.get_recognition_stats()
        
        assert stats['templates']['total_count'] == 5
        assert stats['templates']['default_templates'] == 2
        assert stats['templates']['custom_templates'] == 1
        assert stats['matching'] == {"test": "data"}
        assert stats['filtering'] == {"filter": "data"}
        assert 'consecutive_detections' in stats
        assert 'callbacks_registered' in stats
        assert 'is_processing' in stats
    
    def test_update_confidence_threshold_valid(self, recognition_engine):
        """Test updating confidence threshold with valid value."""
        result = recognition_engine.update_confidence_threshold(0.9)
        
        assert result is True
        assert recognition_engine.sound_matcher.config.confidence_threshold == 0.9
        assert recognition_engine.detection_filter.config.min_confidence_threshold == 0.9
    
    def test_update_confidence_threshold_invalid(self, recognition_engine):
        """Test updating confidence threshold with invalid value."""
        result = recognition_engine.update_confidence_threshold(1.5)
        
        assert result is False
        
        result = recognition_engine.update_confidence_threshold(-0.1)
        
        assert result is False
    
    def test_reset_detection_state(self, recognition_engine):
        """Test resetting detection state."""
        # Set some state
        recognition_engine.consecutive_detections["test"] = 5
        recognition_engine.detection_filter.reset_history = Mock()
        
        recognition_engine.reset_detection_state()
        
        assert len(recognition_engine.consecutive_detections) == 0
        recognition_engine.detection_filter.reset_history.assert_called_once()
    
    def test_save_custom_templates(self, recognition_engine):
        """Test saving custom templates."""
        recognition_engine.template_database.save_all_custom_templates = Mock(return_value=3)
        
        result = recognition_engine.save_custom_templates()
        
        assert result == 3
        recognition_engine.template_database.save_all_custom_templates.assert_called_once()
    
    def test_load_custom_templates(self, recognition_engine):
        """Test loading custom templates."""
        # Mock template database
        recognition_engine.template_database.load_all_custom_templates = Mock(return_value=2)
        recognition_engine.template_database.list_custom_templates = Mock(return_value=["c1", "c2"])
        recognition_engine.template_database.get_template = Mock(return_value=SoundTemplate(
            name="test",
            audio_features=np.random.random((44, 10)),
            sample_rate=22050,
            duration_ms=1000,
            is_custom=True
        ))
        
        # Mock sound matcher
        recognition_engine.sound_matcher.add_template = Mock(return_value=True)
        
        result = recognition_engine.load_custom_templates()
        
        assert result == 2
        assert recognition_engine.sound_matcher.add_template.call_count == 2
    
    def test_validate_configuration_all_valid(self, recognition_engine):
        """Test configuration validation when all configs are valid."""
        # Mock all validate methods to return True
        recognition_engine.config.validate = Mock(return_value=True)
        recognition_engine.feature_extractor.config.validate = Mock(return_value=True)
        recognition_engine.sound_matcher.config.validate = Mock(return_value=True)
        recognition_engine.detection_filter.config.validate = Mock(return_value=True)
        recognition_engine.template_database.validate_all_templates = Mock(return_value={})
        
        validation_results = recognition_engine.validate_configuration()
        
        assert validation_results == {}
    
    def test_validate_configuration_with_errors(self, recognition_engine):
        """Test configuration validation with errors."""
        # Mock some validate methods to return False
        recognition_engine.config.validate = Mock(return_value=False)
        recognition_engine.feature_extractor.config.validate = Mock(return_value=True)
        recognition_engine.sound_matcher.config.validate = Mock(return_value=False)
        recognition_engine.detection_filter.config.validate = Mock(return_value=True)
        recognition_engine.template_database.validate_all_templates = Mock(return_value={
            "template1": ["error1", "error2"]
        })
        
        validation_results = recognition_engine.validate_configuration()
        
        assert 'recognition_config' in validation_results
        assert 'matching_config' in validation_results
        assert 'templates' in validation_results
        assert validation_results['templates'] == {"template1": ["error1", "error2"]}
    
    @pytest.mark.asyncio
    async def test_process_audio_chunk_async(self, recognition_engine, sample_audio_chunk):
        """Test asynchronous audio chunk processing."""
        # Mock synchronous processing
        expected_detections = [Mock()]
        
        with patch.object(recognition_engine, 'process_audio_chunk', return_value=expected_detections):
            detections = await recognition_engine.process_audio_chunk_async(sample_audio_chunk)
        
        assert detections == expected_detections
    
    def test_processing_time_warning(self, recognition_engine, sample_audio_chunk):
        """Test warning when processing time exceeds limit."""
        recognition_engine.config.max_processing_time_ms = 1  # Very low limit
        
        # Mock sound matcher to simulate slow processing
        def slow_detect_sound(audio_data, sample_rate=None):
            import time
            time.sleep(0.01)  # 10ms delay
            return None
        
        recognition_engine.sound_matcher.detect_sound = slow_detect_sound
        
        with patch('src.cs2_alttab.sound_recognition.logger') as mock_logger:
            recognition_engine.process_audio_chunk(sample_audio_chunk)
            
            # Should log a warning about processing time
            mock_logger.warning.assert_called()
            warning_call = mock_logger.warning.call_args[0][0]
            assert "processing took" in warning_call
            assert "limit:" in warning_call