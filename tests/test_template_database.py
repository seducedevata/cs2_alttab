"""
Unit tests for template database module.

Tests the TemplateDatabase class for loading default CS2 templates,
managing custom templates, and template validation.
"""

import pytest
import numpy as np
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch
import json
import pickle

from src.cs2_alttab.template_database import TemplateDatabase, TemplateMetadata
from src.cs2_alttab.feature_extraction import AudioFeatureExtractor
from src.cs2_alttab.models import SoundTemplate


class TestTemplateMetadata:
    """Test TemplateMetadata dataclass."""
    
    def test_default_metadata(self):
        """Test default metadata values."""
        metadata = TemplateMetadata()
        assert metadata.version == "1.0"
        assert metadata.created_timestamp == ""
        assert metadata.template_count == 0
        assert metadata.feature_config is None


class TestTemplateDatabase:
    """Test TemplateDatabase class."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for testing."""
        temp_dir = Path(tempfile.mkdtemp())
        yield temp_dir
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def mock_feature_extractor(self):
        """Create mock feature extractor for testing."""
        extractor = Mock(spec=AudioFeatureExtractor)
        
        # Mock config attribute
        mock_config = Mock()
        mock_config.sample_rate = 22050
        mock_config.n_mfcc = 13
        mock_config.n_fft = 2048
        mock_config.hop_length = 512
        extractor.config = mock_config
        
        # Mock feature extraction to return predictable results
        def mock_extract_combined(audio_data, sample_rate=None):
            # Return features based on audio data length and characteristics
            n_frames = max(1, len(audio_data) // 512)  # Simulate hop_length=512
            
            # Create realistic feature dimensions (39 MFCC + 5 spectral = 44 features)
            features = np.random.random((44, n_frames)).astype(np.float32)
            
            # Make features deterministic based on audio data
            np.random.seed(hash(tuple(audio_data[:10])) % 2**32)
            features = np.random.random((44, n_frames)).astype(np.float32)
            
            return features
        
        extractor.extract_combined_features.side_effect = mock_extract_combined
        return extractor
    
    @pytest.fixture
    def database(self, mock_feature_extractor, temp_dir):
        """Create TemplateDatabase instance for testing."""
        return TemplateDatabase(mock_feature_extractor, temp_dir)
    
    @pytest.fixture
    def sample_audio_data(self):
        """Generate sample audio data for testing."""
        return np.random.random(22050).astype(np.float32)  # 1 second of audio at 22050 Hz
    
    def test_initialization_default(self, temp_dir):
        """Test database initialization with default parameters."""
        db = TemplateDatabase(templates_dir=temp_dir)
        
        assert db.feature_extractor is not None
        assert db.templates_dir == temp_dir
        assert len(db.templates) == 0
        assert db.templates_dir.exists()
    
    def test_initialization_custom(self, mock_feature_extractor, temp_dir):
        """Test database initialization with custom parameters."""
        db = TemplateDatabase(mock_feature_extractor, temp_dir)
        
        assert db.feature_extractor == mock_feature_extractor
        assert db.templates_dir == temp_dir
        assert len(db.templates) == 0
    
    def test_load_default_templates_success(self, database):
        """Test successful loading of default templates."""
        result = database.load_default_templates()
        
        assert result is True
        assert len(database.templates) == 4  # 4 default CS2 templates
        
        # Check that all expected templates are loaded
        expected_templates = [
            "Counter-Terrorists win",
            "Terrorists win", 
            "Bomb has been defused",
            "The bomb has been planted"
        ]
        
        for template_name in expected_templates:
            assert template_name in database.templates
            template = database.templates[template_name]
            assert isinstance(template, SoundTemplate)
            assert template.name == template_name
            assert not template.is_custom
            assert template.file_path is None
            assert template.audio_features is not None
            assert template.audio_features.shape[0] == 44  # 44 features per frame
            assert template.audio_features.shape[1] >= 2  # Multiple time frames
            assert template.sample_rate == 22050
            assert template.duration_ms > 0
    
    def test_load_default_templates_validation(self, database):
        """Test that default templates pass validation."""
        database.load_default_templates()
        
        validation_results = database.validate_all_templates()
        assert len(validation_results) == 0  # No validation errors
    
    def test_add_custom_template_success(self, database, sample_audio_data):
        """Test successful addition of custom template."""
        template_name = "custom_test_sound"
        sample_rate = 22050
        
        result = database.add_custom_template(
            template_name, sample_audio_data, sample_rate, "test.wav"
        )
        
        assert result is True
        assert template_name in database.templates
        
        template = database.templates[template_name]
        assert template.name == template_name
        assert template.is_custom is True
        assert template.file_path == "test.wav"
        assert template.sample_rate == sample_rate
        assert template.duration_ms == 1000  # 1 second of audio
        assert template.audio_features is not None
    
    def test_add_custom_template_invalid_name(self, database, sample_audio_data):
        """Test adding custom template with invalid name."""
        result = database.add_custom_template("", sample_audio_data, 22050)
        assert result is False
        
        result = database.add_custom_template("   ", sample_audio_data, 22050)
        assert result is False
    
    def test_add_custom_template_invalid_audio(self, database):
        """Test adding custom template with invalid audio data."""
        result = database.add_custom_template("test", np.array([]), 22050)
        assert result is False
        
        result = database.add_custom_template("test", None, 22050)
        assert result is False
    
    def test_add_custom_template_invalid_sample_rate(self, database, sample_audio_data):
        """Test adding custom template with invalid sample rate."""
        result = database.add_custom_template("test", sample_audio_data, 0)
        assert result is False
        
        result = database.add_custom_template("test", sample_audio_data, -1000)
        assert result is False
    
    def test_remove_template_existing(self, database):
        """Test removing existing template."""
        database.load_default_templates()
        template_name = "Counter-Terrorists win"
        
        assert template_name in database.templates
        
        result = database.remove_template(template_name)
        assert result is True
        assert template_name not in database.templates
    
    def test_remove_template_nonexistent(self, database):
        """Test removing non-existent template."""
        result = database.remove_template("nonexistent_template")
        assert result is False
    
    def test_remove_custom_template_with_file(self, database, sample_audio_data):
        """Test removing custom template and its file."""
        template_name = "custom_test"
        
        # Add custom template
        database.add_custom_template(template_name, sample_audio_data, 22050)
        
        # Save template to create file
        database.save_custom_template(template_name)
        template_file = database.templates_dir / f"{template_name}.pkl"
        assert template_file.exists()
        
        # Remove template
        result = database.remove_template(template_name)
        assert result is True
        assert template_name not in database.templates
        assert not template_file.exists()
    
    def test_get_template_existing(self, database):
        """Test getting existing template."""
        database.load_default_templates()
        template_name = "Counter-Terrorists win"
        
        template = database.get_template(template_name)
        assert template is not None
        assert template.name == template_name
    
    def test_get_template_nonexistent(self, database):
        """Test getting non-existent template."""
        template = database.get_template("nonexistent")
        assert template is None
    
    def test_list_templates(self, database, sample_audio_data):
        """Test listing all templates."""
        # Initially empty
        assert database.list_templates() == []
        
        # Load default templates
        database.load_default_templates()
        templates = database.list_templates()
        assert len(templates) == 4
        assert "Counter-Terrorists win" in templates
        
        # Add custom template
        database.add_custom_template("custom", sample_audio_data, 22050)
        templates = database.list_templates()
        assert len(templates) == 5
        assert "custom" in templates
    
    def test_list_default_templates(self, database, sample_audio_data):
        """Test listing default templates only."""
        database.load_default_templates()
        database.add_custom_template("custom", sample_audio_data, 22050)
        
        default_templates = database.list_default_templates()
        assert len(default_templates) == 4
        assert "custom" not in default_templates
        assert "Counter-Terrorists win" in default_templates
    
    def test_list_custom_templates(self, database, sample_audio_data):
        """Test listing custom templates only."""
        database.load_default_templates()
        database.add_custom_template("custom1", sample_audio_data, 22050)
        database.add_custom_template("custom2", sample_audio_data, 22050)
        
        custom_templates = database.list_custom_templates()
        assert len(custom_templates) == 2
        assert "custom1" in custom_templates
        assert "custom2" in custom_templates
        assert "Counter-Terrorists win" not in custom_templates
    
    def test_get_template_count(self, database, sample_audio_data):
        """Test getting template count."""
        assert database.get_template_count() == 0
        
        database.load_default_templates()
        assert database.get_template_count() == 4
        
        database.add_custom_template("custom", sample_audio_data, 22050)
        assert database.get_template_count() == 5
    
    def test_get_templates_by_type(self, database, sample_audio_data):
        """Test getting templates separated by type."""
        database.load_default_templates()
        database.add_custom_template("custom", sample_audio_data, 22050)
        
        default_templates, custom_templates = database.get_templates_by_type()
        
        assert len(default_templates) == 4
        assert len(custom_templates) == 1
        assert all(not t.is_custom for t in default_templates)
        assert all(t.is_custom for t in custom_templates)
    
    def test_save_custom_template_success(self, database, sample_audio_data):
        """Test successful saving of custom template."""
        template_name = "custom_save_test"
        
        # Add custom template
        database.add_custom_template(template_name, sample_audio_data, 22050)
        
        # Save template
        result = database.save_custom_template(template_name)
        assert result is True
        
        # Check file exists
        template_file = database.templates_dir / f"{template_name}.pkl"
        assert template_file.exists()
    
    def test_save_custom_template_not_found(self, database):
        """Test saving non-existent template."""
        result = database.save_custom_template("nonexistent")
        assert result is False
    
    def test_save_custom_template_not_custom(self, database):
        """Test saving default template (should warn but not fail)."""
        database.load_default_templates()
        
        result = database.save_custom_template("Counter-Terrorists win")
        assert result is False
    
    def test_load_custom_template_success(self, database, sample_audio_data):
        """Test successful loading of custom template."""
        template_name = "custom_load_test"
        
        # Add and save custom template
        database.add_custom_template(template_name, sample_audio_data, 22050, "test.wav")
        database.save_custom_template(template_name)
        
        # Check file exists before removing from memory
        template_file = database.templates_dir / f"{template_name}.pkl"
        assert template_file.exists()
        
        # Remove from memory (but keep file)
        del database.templates[template_name]
        assert template_name not in database.templates
        
        # Load from disk
        result = database.load_custom_template(template_name)
        assert result is True
        assert template_name in database.templates
        
        template = database.templates[template_name]
        assert template.name == template_name
        assert template.is_custom is True
        assert template.file_path == "test.wav"
    
    def test_load_custom_template_file_not_found(self, database):
        """Test loading custom template when file doesn't exist."""
        result = database.load_custom_template("nonexistent")
        assert result is False
    
    def test_load_custom_template_corrupted_file(self, database, temp_dir):
        """Test loading custom template from corrupted file."""
        # Create corrupted file
        template_file = temp_dir / "corrupted.pkl"
        with open(template_file, 'w') as f:
            f.write("corrupted data")
        
        result = database.load_custom_template("corrupted")
        assert result is False
    
    def test_load_all_custom_templates(self, database, sample_audio_data):
        """Test loading all custom templates from disk."""
        # Add and save multiple custom templates
        template_names = ["custom1", "custom2", "custom3"]
        
        for name in template_names:
            database.add_custom_template(name, sample_audio_data, 22050)
            database.save_custom_template(name)
        
        # Clear memory
        database.clear_all_templates()
        assert database.get_template_count() == 0
        
        # Load all custom templates
        loaded_count = database.load_all_custom_templates()
        assert loaded_count == 3
        assert database.get_template_count() == 3
        
        for name in template_names:
            assert name in database.templates
    
    def test_load_all_custom_templates_no_directory(self, mock_feature_extractor):
        """Test loading custom templates when directory doesn't exist."""
        nonexistent_dir = Path("nonexistent_directory")
        database = TemplateDatabase(mock_feature_extractor, nonexistent_dir)
        
        loaded_count = database.load_all_custom_templates()
        assert loaded_count == 0
    
    def test_save_all_custom_templates(self, database, sample_audio_data):
        """Test saving all custom templates to disk."""
        # Load default templates (should not be saved)
        database.load_default_templates()
        
        # Add custom templates
        custom_names = ["custom1", "custom2"]
        for name in custom_names:
            database.add_custom_template(name, sample_audio_data, 22050)
        
        # Save all custom templates
        saved_count = database.save_all_custom_templates()
        assert saved_count == 2
        
        # Check files exist
        for name in custom_names:
            template_file = database.templates_dir / f"{name}.pkl"
            assert template_file.exists()
    
    def test_validate_all_templates_success(self, database):
        """Test validation of all templates with no errors."""
        database.load_default_templates()
        
        validation_results = database.validate_all_templates()
        assert len(validation_results) == 0
    
    def test_validate_all_templates_with_errors(self, database):
        """Test validation with invalid templates."""
        # Add invalid template directly (bypass normal validation)
        invalid_template = SoundTemplate(
            name="",  # Invalid empty name
            audio_features=np.array([]),  # Invalid empty features
            sample_rate=-1,  # Invalid negative sample rate
            duration_ms=0,  # Invalid zero duration
            is_custom=False
        )
        
        database.templates["invalid"] = invalid_template
        
        validation_results = database.validate_all_templates()
        assert len(validation_results) == 1
        assert "invalid" in validation_results
        assert len(validation_results["invalid"]) > 0  # Should have multiple errors
    
    def test_get_database_stats(self, database, sample_audio_data):
        """Test getting database statistics."""
        # Initially empty
        stats = database.get_database_stats()
        assert stats['total_templates'] == 0
        assert stats['default_templates'] == 0
        assert stats['custom_templates'] == 0
        
        # Load default templates and add custom
        database.load_default_templates()
        database.add_custom_template("custom", sample_audio_data, 22050)
        
        stats = database.get_database_stats()
        assert stats['total_templates'] == 5
        assert stats['default_templates'] == 4
        assert stats['custom_templates'] == 1
        assert len(stats['default_template_names']) == 4
        assert len(stats['custom_template_names']) == 1
        assert 'feature_extractor_config' in stats
    
    def test_clear_all_templates(self, database):
        """Test clearing all templates from memory."""
        database.load_default_templates()
        assert database.get_template_count() > 0
        
        database.clear_all_templates()
        assert database.get_template_count() == 0
        assert len(database.templates) == 0
    
    def test_export_templates_metadata(self, database, sample_audio_data, temp_dir):
        """Test exporting template metadata to JSON."""
        # Load templates
        database.load_default_templates()
        database.add_custom_template("custom", sample_audio_data, 22050, "custom.wav")
        
        # Export metadata
        metadata_file = temp_dir / "metadata.json"
        result = database.export_templates_metadata(metadata_file)
        
        assert result is True
        assert metadata_file.exists()
        
        # Check metadata content
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        
        assert metadata['version'] == "1.0"
        assert metadata['template_count'] == 5
        assert len(metadata['templates']) == 5
        
        # Check specific template metadata
        assert "Counter-Terrorists win" in metadata['templates']
        assert "custom" in metadata['templates']
        
        ct_template = metadata['templates']["Counter-Terrorists win"]
        assert ct_template['is_custom'] is False
        assert ct_template['sample_rate'] == 22050
        
        custom_template = metadata['templates']["custom"]
        assert custom_template['is_custom'] is True
        assert custom_template['file_path'] == "custom.wav"
    
    def test_export_templates_metadata_error(self, database, temp_dir):
        """Test exporting metadata with file write error."""
        # Try to export to invalid path
        invalid_path = temp_dir / "nonexistent_dir" / "metadata.json"
        
        result = database.export_templates_metadata(invalid_path)
        assert result is False
    
    def test_default_template_features_shape(self, database):
        """Test that default templates have correct feature shapes."""
        database.load_default_templates()
        
        for template_name in database.list_default_templates():
            template = database.get_template(template_name)
            
            # Features should have 44 feature dimensions (13 MFCC + 13 Delta + 13 Delta-Delta + 5 Spectral)
            assert template.audio_features.shape[0] == 44
            
            # Should have multiple time frames
            assert template.audio_features.shape[1] >= 2
    
    def test_default_template_data_integrity(self, database):
        """Test that default template data is consistent."""
        database.load_default_templates()
        
        for template_name in ["Counter-Terrorists win", "Terrorists win", 
                             "Bomb has been defused", "The bomb has been planted"]:
            template = database.get_template(template_name)
            
            assert template is not None
            assert template.name == template_name
            assert template.sample_rate == 22050
            assert template.duration_ms > 0
            assert not template.is_custom
            assert template.file_path is None
            assert template.audio_features.dtype == np.float32
    
    def test_feature_extractor_integration(self, database, sample_audio_data):
        """Test integration with feature extractor."""
        # Mock should be called when adding custom template
        database.add_custom_template("test", sample_audio_data, 22050)
        
        # Verify feature extractor was called
        database.feature_extractor.extract_combined_features.assert_called_once_with(
            sample_audio_data, 22050
        )
    
    def test_template_persistence_roundtrip(self, database, sample_audio_data):
        """Test complete save/load cycle for custom templates."""
        template_name = "roundtrip_test"
        original_file_path = "original.wav"
        
        # Add custom template
        database.add_custom_template(template_name, sample_audio_data, 22050, original_file_path)
        original_template = database.get_template(template_name)
        
        # Save to disk
        database.save_custom_template(template_name)
        
        # Remove from memory (but keep file)
        del database.templates[template_name]
        
        # Load from disk
        database.load_custom_template(template_name)
        loaded_template = database.get_template(template_name)
        
        # Compare original and loaded templates
        assert loaded_template.name == original_template.name
        assert loaded_template.sample_rate == original_template.sample_rate
        assert loaded_template.duration_ms == original_template.duration_ms
        assert loaded_template.is_custom == original_template.is_custom
        assert loaded_template.file_path == original_template.file_path
        assert np.array_equal(loaded_template.audio_features, original_template.audio_features)
    
    def test_concurrent_template_operations(self, database, sample_audio_data):
        """Test multiple template operations in sequence."""
        # Load defaults
        database.load_default_templates()
        initial_count = database.get_template_count()
        
        # Add multiple custom templates
        custom_names = ["concurrent1", "concurrent2", "concurrent3"]
        for name in custom_names:
            result = database.add_custom_template(name, sample_audio_data, 22050)
            assert result is True
        
        assert database.get_template_count() == initial_count + 3
        
        # Save all custom templates
        saved_count = database.save_all_custom_templates()
        assert saved_count == 3
        
        # Remove some templates
        database.remove_template("concurrent2")
        assert database.get_template_count() == initial_count + 2
        
        # Load all custom templates (should reload the removed one)
        loaded_count = database.load_all_custom_templates()
        assert loaded_count >= 1  # At least the removed one should be reloaded
        
        # Validate all templates
        validation_results = database.validate_all_templates()
        assert len(validation_results) == 0