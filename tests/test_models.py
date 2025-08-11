"""
Unit tests for core data models.

Tests validation, serialization, and deserialization of AudioDetection,
AppConfig, and SoundTemplate models.
"""

import unittest
import tempfile
import json
from datetime import datetime
from pathlib import Path
import numpy as np

from src.cs2_alttab.models import AudioDetection, AppConfig, SoundTemplate


class TestAudioDetection(unittest.TestCase):
    """Test cases for AudioDetection model."""
    
    def setUp(self):
        """Set up test data."""
        self.sample_audio = np.random.rand(1024).astype(np.float32)
        self.detection = AudioDetection(
            sound_name="Counter-Terrorists win",
            confidence=0.85,
            timestamp=datetime.now(),
            audio_chunk=self.sample_audio,
            triggered_action=True
        )
    
    def test_creation(self):
        """Test AudioDetection creation."""
        self.assertEqual(self.detection.sound_name, "Counter-Terrorists win")
        self.assertEqual(self.detection.confidence, 0.85)
        self.assertTrue(self.detection.triggered_action)
        np.testing.assert_array_equal(self.detection.audio_chunk, self.sample_audio)
    
    def test_to_dict(self):
        """Test conversion to dictionary."""
        data = self.detection.to_dict()
        
        self.assertEqual(data['sound_name'], "Counter-Terrorists win")
        self.assertEqual(data['confidence'], 0.85)
        self.assertTrue(data['triggered_action'])
        self.assertEqual(data['audio_chunk_shape'], (1024,))
        self.assertIsInstance(data['timestamp'], str)
    
    def test_from_dict(self):
        """Test creation from dictionary."""
        data = self.detection.to_dict()
        restored = AudioDetection.from_dict(data, self.sample_audio)
        
        self.assertEqual(restored.sound_name, self.detection.sound_name)
        self.assertEqual(restored.confidence, self.detection.confidence)
        self.assertEqual(restored.triggered_action, self.detection.triggered_action)
        np.testing.assert_array_equal(restored.audio_chunk, self.sample_audio)
    
    def test_serialization_without_audio(self):
        """Test serialization without audio chunk."""
        detection = AudioDetection(
            sound_name="Test sound",
            confidence=0.9,
            timestamp=datetime.now(),
            audio_chunk=None,
            triggered_action=False
        )
        
        data = detection.to_dict()
        self.assertIsNone(data['audio_chunk_shape'])


class TestAppConfig(unittest.TestCase):
    """Test cases for AppConfig model."""
    
    def setUp(self):
        """Set up test configuration."""
        self.config = AppConfig(
            audio_device_id="test_device",
            confidence_threshold=0.75,
            throttle_delay_ms=1500,
            enabled_sounds=["sound1", "sound2"],
            monitoring_enabled=False
        )
    
    def test_creation_with_defaults(self):
        """Test AppConfig creation with default values."""
        config = AppConfig()
        
        self.assertIsNone(config.audio_device_id)
        self.assertEqual(config.confidence_threshold, 0.8)
        self.assertEqual(config.throttle_delay_ms, 2000)
        self.assertTrue(config.monitoring_enabled)
        self.assertEqual(len(config.enabled_sounds), 4)  # Default CS2 sounds
    
    def test_validation_valid_config(self):
        """Test validation of valid configuration."""
        errors = self.config.validate()
        self.assertEqual(len(errors), 0)
    
    def test_validation_invalid_confidence(self):
        """Test validation with invalid confidence threshold."""
        self.config.confidence_threshold = 1.5
        errors = self.config.validate()
        self.assertIn("confidence_threshold must be between 0.0 and 1.0", errors)
        
        self.config.confidence_threshold = -0.1
        errors = self.config.validate()
        self.assertIn("confidence_threshold must be between 0.0 and 1.0", errors)
    
    def test_validation_invalid_throttle(self):
        """Test validation with invalid throttle delay."""
        self.config.throttle_delay_ms = -100
        errors = self.config.validate()
        self.assertIn("throttle_delay_ms must be non-negative", errors)
    
    def test_validation_invalid_trigger_method(self):
        """Test validation with invalid trigger method."""
        self.config.preferred_trigger_method = "invalid_method"
        errors = self.config.validate()
        self.assertTrue(any("preferred_trigger_method must be one of" in error for error in errors))
    
    def test_validation_invalid_library_size(self):
        """Test validation with invalid library size."""
        self.config.max_template_library_size = 0
        errors = self.config.validate()
        self.assertIn("max_template_library_size must be positive", errors)
    
    def test_to_dict(self):
        """Test conversion to dictionary."""
        data = self.config.to_dict()
        
        self.assertEqual(data['audio_device_id'], "test_device")
        self.assertEqual(data['confidence_threshold'], 0.75)
        self.assertEqual(data['throttle_delay_ms'], 1500)
        self.assertEqual(data['enabled_sounds'], ["sound1", "sound2"])
        self.assertFalse(data['monitoring_enabled'])
    
    def test_from_dict(self):
        """Test creation from dictionary."""
        data = self.config.to_dict()
        restored = AppConfig.from_dict(data)
        
        self.assertEqual(restored.audio_device_id, self.config.audio_device_id)
        self.assertEqual(restored.confidence_threshold, self.config.confidence_threshold)
        self.assertEqual(restored.throttle_delay_ms, self.config.throttle_delay_ms)
        self.assertEqual(restored.enabled_sounds, self.config.enabled_sounds)
        self.assertEqual(restored.monitoring_enabled, self.config.monitoring_enabled)
    
    def test_file_serialization(self):
        """Test saving and loading configuration from file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_path = Path(f.name)
        
        try:
            # Save configuration
            self.config.save_to_file(temp_path)
            self.assertTrue(temp_path.exists())
            
            # Load configuration
            loaded_config = AppConfig.load_from_file(temp_path)
            
            # Verify loaded configuration matches original
            self.assertEqual(loaded_config.audio_device_id, self.config.audio_device_id)
            self.assertEqual(loaded_config.confidence_threshold, self.config.confidence_threshold)
            self.assertEqual(loaded_config.enabled_sounds, self.config.enabled_sounds)
            
        finally:
            # Clean up
            if temp_path.exists():
                temp_path.unlink()


class TestSoundTemplate(unittest.TestCase):
    """Test cases for SoundTemplate model."""
    
    def setUp(self):
        """Set up test template."""
        self.features = np.random.rand(13, 100).astype(np.float32)  # MFCC features
        self.template = SoundTemplate(
            name="Test Template",
            audio_features=self.features,
            sample_rate=44100,
            duration_ms=2000,
            is_custom=True,
            file_path="/path/to/audio.wav"
        )
    
    def test_creation(self):
        """Test SoundTemplate creation."""
        self.assertEqual(self.template.name, "Test Template")
        self.assertEqual(self.template.sample_rate, 44100)
        self.assertEqual(self.template.duration_ms, 2000)
        self.assertTrue(self.template.is_custom)
        self.assertEqual(self.template.file_path, "/path/to/audio.wav")
        np.testing.assert_array_equal(self.template.audio_features, self.features)
    
    def test_validation_valid_template(self):
        """Test validation of valid template."""
        errors = self.template.validate()
        self.assertEqual(len(errors), 0)
    
    def test_validation_empty_name(self):
        """Test validation with empty name."""
        self.template.name = ""
        errors = self.template.validate()
        self.assertIn("name cannot be empty", errors)
        
        self.template.name = "   "
        errors = self.template.validate()
        self.assertIn("name cannot be empty", errors)
    
    def test_validation_invalid_sample_rate(self):
        """Test validation with invalid sample rate."""
        self.template.sample_rate = 0
        errors = self.template.validate()
        self.assertIn("sample_rate must be positive", errors)
        
        self.template.sample_rate = -1000
        errors = self.template.validate()
        self.assertIn("sample_rate must be positive", errors)
    
    def test_validation_invalid_duration(self):
        """Test validation with invalid duration."""
        self.template.duration_ms = 0
        errors = self.template.validate()
        self.assertIn("duration_ms must be positive", errors)
        
        self.template.duration_ms = -500
        errors = self.template.validate()
        self.assertIn("duration_ms must be positive", errors)
    
    def test_validation_missing_features(self):
        """Test validation with missing audio features."""
        self.template.audio_features = None
        errors = self.template.validate()
        self.assertIn("audio_features cannot be None", errors)
        
        self.template.audio_features = np.array([])
        errors = self.template.validate()
        self.assertIn("audio_features cannot be empty", errors)
    
    def test_validation_custom_without_path(self):
        """Test validation of custom template without file path."""
        self.template.file_path = None
        errors = self.template.validate()
        self.assertIn("custom templates must have a file_path", errors)
    
    def test_validation_builtin_template(self):
        """Test validation of built-in template (no file path required)."""
        template = SoundTemplate(
            name="Counter-Terrorists win",
            audio_features=self.features,
            sample_rate=44100,
            duration_ms=1500,
            is_custom=False,
            file_path=None
        )
        
        errors = template.validate()
        self.assertEqual(len(errors), 0)
    
    def test_to_dict(self):
        """Test conversion to dictionary."""
        data = self.template.to_dict()
        
        self.assertEqual(data['name'], "Test Template")
        self.assertEqual(data['sample_rate'], 44100)
        self.assertEqual(data['duration_ms'], 2000)
        self.assertTrue(data['is_custom'])
        self.assertEqual(data['file_path'], "/path/to/audio.wav")
        self.assertEqual(data['features_shape'], (13, 100))
    
    def test_from_dict(self):
        """Test creation from dictionary."""
        data = self.template.to_dict()
        restored = SoundTemplate.from_dict(data, self.features)
        
        self.assertEqual(restored.name, self.template.name)
        self.assertEqual(restored.sample_rate, self.template.sample_rate)
        self.assertEqual(restored.duration_ms, self.template.duration_ms)
        self.assertEqual(restored.is_custom, self.template.is_custom)
        self.assertEqual(restored.file_path, self.template.file_path)
        np.testing.assert_array_equal(restored.audio_features, self.features)
    
    def test_serialization_without_features(self):
        """Test serialization without audio features."""
        template = SoundTemplate(
            name="Test",
            audio_features=None,
            sample_rate=44100,
            duration_ms=1000,
            is_custom=False
        )
        
        data = template.to_dict()
        self.assertIsNone(data['features_shape'])


if __name__ == '__main__':
    unittest.main()