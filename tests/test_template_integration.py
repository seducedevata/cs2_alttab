"""
Integration tests for template database with sound matching.

Tests the integration between TemplateDatabase and SoundMatcher to verify
that default CS2 templates can be loaded and used for sound detection.
"""

import pytest
import numpy as np
import tempfile
import shutil
from pathlib import Path

from src.cs2_alttab.template_database import TemplateDatabase
from src.cs2_alttab.sound_matching import SoundMatcher
from src.cs2_alttab.feature_extraction import AudioFeatureExtractor


class TestTemplateIntegration:
    """Test integration between TemplateDatabase and SoundMatcher."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for testing."""
        temp_dir = Path(tempfile.mkdtemp())
        yield temp_dir
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def feature_extractor(self):
        """Create real feature extractor for integration testing."""
        return AudioFeatureExtractor()
    
    @pytest.fixture
    def template_database(self, feature_extractor, temp_dir):
        """Create TemplateDatabase instance for testing."""
        return TemplateDatabase(feature_extractor, temp_dir)
    
    @pytest.fixture
    def sound_matcher(self, feature_extractor):
        """Create SoundMatcher instance for testing."""
        return SoundMatcher(feature_extractor)
    
    @pytest.fixture
    def sample_audio(self):
        """Generate sample audio data for testing."""
        # Generate 1 second of audio with some structure
        t = np.linspace(0, 1, 22050)
        # Create a signal with multiple frequency components
        audio = (np.sin(2 * np.pi * 440 * t) +  # A4 note
                0.5 * np.sin(2 * np.pi * 880 * t) +  # A5 note
                0.3 * np.sin(2 * np.pi * 1320 * t))  # E6 note
        
        # Add some noise for realism
        noise = np.random.normal(0, 0.1, len(audio))
        audio = audio + noise
        
        # Normalize
        audio = audio / np.max(np.abs(audio))
        
        return audio.astype(np.float32)
    
    def test_load_default_templates_into_matcher(self, template_database, sound_matcher):
        """Test loading default templates into sound matcher."""
        # Load default templates
        result = template_database.load_default_templates()
        assert result is True
        assert template_database.get_template_count() == 4
        
        # Add templates to sound matcher
        added_count = 0
        for template_name in template_database.list_templates():
            template = template_database.get_template(template_name)
            success = sound_matcher.add_template(template)
            if success:
                added_count += 1
        
        assert added_count == 4
        assert sound_matcher.get_template_count() == 4
        
        # Verify template names match
        db_templates = set(template_database.list_templates())
        matcher_templates = set(sound_matcher.list_templates())
        assert db_templates == matcher_templates
    
    def test_sound_detection_with_default_templates(self, template_database, sound_matcher, sample_audio):
        """Test sound detection using default templates."""
        # Load and add default templates
        template_database.load_default_templates()
        
        for template_name in template_database.list_templates():
            template = template_database.get_template(template_name)
            sound_matcher.add_template(template)
        
        # Try to match sample audio
        matches = sound_matcher.match_audio(sample_audio)
        
        # Should get matches (even if confidence is low)
        assert len(matches) == 4  # One match per template
        
        # All matches should have valid confidence scores
        for match in matches:
            assert 0.0 <= match.confidence <= 1.0
            assert match.distance >= 0.0
            assert match.template_name in template_database.list_templates()
            assert match.processing_time_ms >= 0.0
    
    def test_custom_template_integration(self, template_database, sound_matcher, sample_audio):
        """Test integration with custom templates."""
        # Add custom template to database
        custom_name = "test_custom_sound"
        result = template_database.add_custom_template(
            custom_name, sample_audio, 22050, "test.wav"
        )
        assert result is True
        
        # Get custom template and add to matcher
        custom_template = template_database.get_template(custom_name)
        assert custom_template is not None
        assert custom_template.is_custom is True
        
        success = sound_matcher.add_template(custom_template)
        assert success is True
        
        # Test matching against the same audio (should have high confidence)
        matches = sound_matcher.match_audio(sample_audio)
        assert len(matches) == 1
        
        best_match = matches[0]
        assert best_match.template_name == custom_name
        # Should have relatively high confidence since it's the same audio
        assert best_match.confidence > 0.1  # At least some similarity
    
    def test_template_persistence_integration(self, template_database, sound_matcher, sample_audio, temp_dir):
        """Test template persistence with sound matcher integration."""
        custom_name = "persistent_test"
        
        # Add and save custom template
        template_database.add_custom_template(custom_name, sample_audio, 22050)
        template_database.save_custom_template(custom_name)
        
        # Clear database and matcher
        template_database.clear_all_templates()
        assert template_database.get_template_count() == 0
        
        # Load custom template from disk
        loaded_count = template_database.load_all_custom_templates()
        assert loaded_count == 1
        assert custom_name in template_database.list_templates()
        
        # Add loaded template to matcher
        loaded_template = template_database.get_template(custom_name)
        success = sound_matcher.add_template(loaded_template)
        assert success is True
        
        # Test matching
        matches = sound_matcher.match_audio(sample_audio)
        assert len(matches) == 1
        assert matches[0].template_name == custom_name
    
    def test_mixed_template_types_integration(self, template_database, sound_matcher, sample_audio):
        """Test integration with both default and custom templates."""
        # Load default templates
        template_database.load_default_templates()
        
        # Add custom template
        custom_name = "mixed_test_custom"
        template_database.add_custom_template(custom_name, sample_audio, 22050)
        
        # Add all templates to matcher
        for template_name in template_database.list_templates():
            template = template_database.get_template(template_name)
            sound_matcher.add_template(template)
        
        # Should have 5 templates total (4 default + 1 custom)
        assert sound_matcher.get_template_count() == 5
        
        # Test matching
        matches = sound_matcher.match_audio(sample_audio)
        assert len(matches) == 5
        
        # Verify we have both types of templates
        default_matches = [m for m in matches if not template_database.get_template(m.template_name).is_custom]
        custom_matches = [m for m in matches if template_database.get_template(m.template_name).is_custom]
        
        assert len(default_matches) == 4
        assert len(custom_matches) == 1
        assert custom_matches[0].template_name == custom_name
    
    def test_template_validation_integration(self, template_database, sound_matcher):
        """Test that invalid templates are rejected by both systems."""
        # Load default templates (should all be valid)
        template_database.load_default_templates()
        validation_results = template_database.validate_all_templates()
        assert len(validation_results) == 0  # No validation errors
        
        # Add all valid templates to matcher
        added_count = 0
        for template_name in template_database.list_templates():
            template = template_database.get_template(template_name)
            if sound_matcher.add_template(template):
                added_count += 1
        
        assert added_count == 4  # All templates should be added successfully
    
    def test_feature_extraction_consistency(self, template_database, sound_matcher, sample_audio):
        """Test that feature extraction is consistent between database and matcher."""
        # Add custom template to database (this extracts features)
        custom_name = "consistency_test"
        template_database.add_custom_template(custom_name, sample_audio, 22050)
        
        # Get the template with extracted features
        template = template_database.get_template(custom_name)
        original_features = template.audio_features.copy()
        
        # Add to matcher and test matching
        sound_matcher.add_template(template)
        matches = sound_matcher.match_audio(sample_audio)
        
        # Should get a match with the same template
        assert len(matches) == 1
        assert matches[0].template_name == custom_name
        
        # The features in the template should be unchanged
        assert np.array_equal(template.audio_features, original_features)
    
    def test_database_stats_integration(self, template_database, sound_matcher, sample_audio):
        """Test database statistics with sound matcher integration."""
        # Load default templates and add custom
        template_database.load_default_templates()
        template_database.add_custom_template("stats_test", sample_audio, 22050)
        
        # Get database stats
        stats = template_database.get_database_stats()
        
        assert stats['total_templates'] == 5
        assert stats['default_templates'] == 4
        assert stats['custom_templates'] == 1
        assert len(stats['default_template_names']) == 4
        assert len(stats['custom_template_names']) == 1
        assert 'stats_test' in stats['custom_template_names']
        
        # Add all templates to matcher
        for template_name in template_database.list_templates():
            template = template_database.get_template(template_name)
            sound_matcher.add_template(template)
        
        # Matcher stats should match database stats
        matcher_stats = sound_matcher.get_matching_stats()
        assert matcher_stats['template_count'] == stats['total_templates']
        assert set(matcher_stats['template_names']) == set(stats['default_template_names'] + stats['custom_template_names'])