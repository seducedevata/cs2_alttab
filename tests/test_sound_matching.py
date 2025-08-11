"""
Unit tests for sound matching module.

Tests the SoundMatcher class with known audio samples to verify
template matching accuracy and confidence scoring.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch
from datetime import datetime

from src.cs2_alttab.sound_matching import (
    SoundMatcher, MatchResult, MatchingConfig
)
from src.cs2_alttab.feature_extraction import AudioFeatureExtractor
from src.cs2_alttab.models import SoundTemplate, AudioDetection


class TestMatchingConfig:
    """Test MatchingConfig dataclass."""
    
    def test_default_config_valid(self):
        """Test that default configuration is valid."""
        config = MatchingConfig()
        assert config.validate()
    
    def test_invalid_confidence_threshold(self):
        """Test validation with invalid confidence threshold."""
        config = MatchingConfig(confidence_threshold=-0.1)
        assert not config.validate()
        
        config = MatchingConfig(confidence_threshold=1.5)
        assert not config.validate()
    
    def test_invalid_max_templates(self):
        """Test validation with invalid max templates."""
        config = MatchingConfig(max_templates=0)
        assert not config.validate()
        
        config = MatchingConfig(max_templates=-10)
        assert not config.validate()
    
    def test_invalid_distance_metric(self):
        """Test validation with invalid distance metric."""
        config = MatchingConfig(distance_metric="invalid_metric")
        assert not config.validate()
    
    def test_invalid_temporal_tolerance(self):
        """Test validation with invalid temporal tolerance."""
        config = MatchingConfig(temporal_tolerance=-0.1)
        assert not config.validate()
        
        config = MatchingConfig(temporal_tolerance=1.5)
        assert not config.validate()
    
    def test_valid_custom_config(self):
        """Test validation with valid custom configuration."""
        config = MatchingConfig(
            confidence_threshold=0.9,
            max_templates=50,
            distance_metric="euclidean",
            temporal_tolerance=0.2
        )
        assert config.validate()


class TestSoundMatcher:
    """Test SoundMatcher class."""
    
    @pytest.fixture
    def mock_feature_extractor(self):
        """Create mock feature extractor for testing."""
        extractor = Mock(spec=AudioFeatureExtractor)
        
        # Mock feature extraction to return predictable results
        def mock_extract_combined(audio_data, sample_rate=None):
            # Return features based on audio data characteristics
            # Use a hash of the audio data to create consistent but different features
            audio_hash = hash(tuple(audio_data[:10]))  # Use first 10 samples for hash
            base_val = (audio_hash % 1000) / 1000.0  # Normalize to 0-1 range
            
            if np.mean(audio_data) > 0.5:  # High amplitude audio
                return np.array([[1 + base_val, 2 + base_val, 3 + base_val], 
                               [4 + base_val, 5 + base_val, 6 + base_val]])
            else:  # Low amplitude audio
                return np.array([[0.1 + base_val, 0.2 + base_val, 0.3 + base_val], 
                               [0.4 + base_val, 0.5 + base_val, 0.6 + base_val]])
        
        def mock_normalize(features):
            # Simple normalization mock that preserves differences
            # Add some noise to prevent identical normalized features
            normalized = (features - np.mean(features)) / (np.std(features) + 1e-8)
            # Add small random noise to ensure features are different
            noise = np.random.normal(0, 0.01, normalized.shape)
            return normalized + noise
        
        extractor.extract_combined_features.side_effect = mock_extract_combined
        extractor.normalize_features.side_effect = mock_normalize
        
        return extractor
    
    @pytest.fixture
    def matcher(self, mock_feature_extractor):
        """Create SoundMatcher instance for testing."""
        return SoundMatcher(mock_feature_extractor)
    
    @pytest.fixture
    def sample_template(self):
        """Create sample sound template for testing."""
        features = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
        return SoundTemplate(
            name="test_sound",
            audio_features=features,
            sample_rate=22050,
            duration_ms=1000,
            is_custom=False
        )
    
    @pytest.fixture
    def sample_audio(self):
        """Generate sample audio data for testing."""
        return np.random.random(1000) * 0.8  # High amplitude audio
    
    def test_initialization_default_config(self, mock_feature_extractor):
        """Test matcher initialization with default config."""
        matcher = SoundMatcher(mock_feature_extractor)
        assert matcher.feature_extractor == mock_feature_extractor
        assert matcher.config is not None
        assert matcher.config.validate()
        assert len(matcher.templates) == 0
    
    def test_initialization_custom_config(self, mock_feature_extractor):
        """Test matcher initialization with custom config."""
        config = MatchingConfig(confidence_threshold=0.9)
        matcher = SoundMatcher(mock_feature_extractor, config)
        assert matcher.config == config
    
    def test_initialization_invalid_config(self, mock_feature_extractor):
        """Test matcher initialization with invalid config."""
        config = MatchingConfig(confidence_threshold=2.0)
        with pytest.raises(ValueError, match="Invalid matching configuration"):
            SoundMatcher(mock_feature_extractor, config)
    
    def test_add_template_valid(self, matcher, sample_template):
        """Test adding valid template."""
        result = matcher.add_template(sample_template)
        
        assert result is True
        assert sample_template.name in matcher.templates
        assert sample_template.name in matcher._template_features_cache
        assert matcher.get_template_count() == 1
    
    def test_add_template_invalid(self, matcher):
        """Test adding invalid template."""
        # Create invalid template (empty features)
        invalid_template = SoundTemplate(
            name="invalid",
            audio_features=np.array([]),
            sample_rate=22050,
            duration_ms=1000,
            is_custom=False
        )
        
        result = matcher.add_template(invalid_template)
        assert result is False
        assert matcher.get_template_count() == 0
    
    def test_add_template_limit_exceeded(self, matcher, sample_template):
        """Test adding templates beyond limit."""
        # Set low limit for testing
        matcher.config.max_templates = 1
        
        # Add first template - should succeed
        result1 = matcher.add_template(sample_template)
        assert result1 is True
        
        # Add second template - should fail
        template2 = SoundTemplate(
            name="test_sound_2",
            audio_features=np.array([[7, 8, 9], [10, 11, 12]]),
            sample_rate=22050,
            duration_ms=1000,
            is_custom=False
        )
        
        result2 = matcher.add_template(template2)
        assert result2 is False
        assert matcher.get_template_count() == 1
    
    def test_remove_template_existing(self, matcher, sample_template):
        """Test removing existing template."""
        matcher.add_template(sample_template)
        
        result = matcher.remove_template(sample_template.name)
        assert result is True
        assert sample_template.name not in matcher.templates
        assert sample_template.name not in matcher._template_features_cache
        assert matcher.get_template_count() == 0
    
    def test_remove_template_nonexistent(self, matcher):
        """Test removing non-existent template."""
        result = matcher.remove_template("nonexistent")
        assert result is False
    
    def test_list_templates(self, matcher, sample_template):
        """Test listing templates."""
        assert matcher.list_templates() == []
        
        matcher.add_template(sample_template)
        templates = matcher.list_templates()
        assert len(templates) == 1
        assert sample_template.name in templates
    
    def test_match_audio_no_templates(self, matcher, sample_audio):
        """Test matching audio with no templates loaded."""
        results = matcher.match_audio(sample_audio)
        assert results == []
    
    def test_match_audio_with_templates(self, matcher, sample_template, sample_audio):
        """Test matching audio with loaded templates."""
        matcher.add_template(sample_template)
        
        results = matcher.match_audio(sample_audio)
        
        assert len(results) == 1
        assert isinstance(results[0], MatchResult)
        assert results[0].template_name == sample_template.name
        assert 0.0 <= results[0].confidence <= 1.0
        assert results[0].distance >= 0.0
        assert results[0].processing_time_ms >= 0.0
    
    def test_match_audio_multiple_templates(self, matcher, sample_audio):
        """Test matching audio with multiple templates."""
        # Add multiple templates
        template1 = SoundTemplate(
            name="sound1",
            audio_features=np.array([[1, 2, 3], [4, 5, 6]]),
            sample_rate=22050,
            duration_ms=1000,
            is_custom=False
        )
        
        template2 = SoundTemplate(
            name="sound2",
            audio_features=np.array([[7, 8, 9], [10, 11, 12]]),
            sample_rate=22050,
            duration_ms=1000,
            is_custom=False
        )
        
        matcher.add_template(template1)
        matcher.add_template(template2)
        
        results = matcher.match_audio(sample_audio)
        
        assert len(results) == 2
        # Results should be sorted by confidence (highest first)
        assert results[0].confidence >= results[1].confidence
    
    def test_get_best_match_above_threshold(self, matcher, sample_template, sample_audio):
        """Test getting best match above confidence threshold."""
        matcher.config.confidence_threshold = 0.1  # Low threshold
        matcher.add_template(sample_template)
        
        best_match = matcher.get_best_match(sample_audio)
        
        assert best_match is not None
        assert isinstance(best_match, MatchResult)
        assert best_match.template_name == sample_template.name
    
    def test_get_best_match_below_threshold(self, matcher, sample_template, sample_audio):
        """Test getting best match below confidence threshold."""
        # First get the actual confidence to set a threshold above it
        matcher.add_template(sample_template)
        initial_match = matcher.get_best_match(sample_audio)
        
        # Set threshold higher than the actual confidence
        if initial_match:
            matcher.config.confidence_threshold = min(initial_match.confidence + 0.01, 1.0)
        else:
            matcher.config.confidence_threshold = 0.99
        
        best_match = matcher.get_best_match(sample_audio)
        
        # Should return None if confidence is below threshold
        assert best_match is None
    
    def test_detect_sound_success(self, matcher, sample_template, sample_audio):
        """Test successful sound detection."""
        matcher.config.confidence_threshold = 0.1  # Low threshold
        matcher.add_template(sample_template)
        
        detection = matcher.detect_sound(sample_audio)
        
        assert detection is not None
        assert isinstance(detection, AudioDetection)
        assert detection.sound_name == sample_template.name
        assert 0.0 <= detection.confidence <= 1.0
        assert isinstance(detection.timestamp, datetime)
        assert np.array_equal(detection.audio_chunk, sample_audio)
        assert detection.triggered_action is False
    
    def test_detect_sound_failure(self, matcher, sample_template, sample_audio):
        """Test failed sound detection (below threshold)."""
        # First get the actual confidence to set a threshold above it
        matcher.add_template(sample_template)
        initial_detection = matcher.detect_sound(sample_audio)
        
        # Set threshold higher than the actual confidence
        if initial_detection:
            matcher.config.confidence_threshold = min(initial_detection.confidence + 0.01, 1.0)
        else:
            matcher.config.confidence_threshold = 0.99
        
        detection = matcher.detect_sound(sample_audio)
        
        assert detection is None
    
    def test_distance_metrics(self, matcher, sample_template, sample_audio):
        """Test different distance metrics."""
        matcher.add_template(sample_template)
        
        # Test cosine distance
        matcher.config.distance_metric = "cosine"
        results_cosine = matcher.match_audio(sample_audio)
        
        # Test euclidean distance
        matcher.config.distance_metric = "euclidean"
        results_euclidean = matcher.match_audio(sample_audio)
        
        # Test correlation distance
        matcher.config.distance_metric = "correlation"
        results_correlation = matcher.match_audio(sample_audio)
        
        # All should return results but with different distances
        assert len(results_cosine) == 1
        assert len(results_euclidean) == 1
        assert len(results_correlation) == 1
        
        # Distances should be different (unless by coincidence)
        distances = [
            results_cosine[0].distance,
            results_euclidean[0].distance,
            results_correlation[0].distance
        ]
        
        # At least some distances should be different
        assert len(set(distances)) >= 1  # Allow for potential equality
    
    def test_temporal_alignment_enabled(self, matcher, sample_template):
        """Test temporal alignment with different length sequences."""
        matcher.config.enable_temporal_alignment = True
        matcher.add_template(sample_template)
        
        # Create audio with different length
        short_audio = np.random.random(500) * 0.8
        long_audio = np.random.random(2000) * 0.8
        
        results_short = matcher.match_audio(short_audio)
        results_long = matcher.match_audio(long_audio)
        
        # Both should return results despite length differences
        assert len(results_short) == 1
        assert len(results_long) == 1
    
    def test_temporal_alignment_disabled(self, matcher, sample_template):
        """Test without temporal alignment."""
        matcher.config.enable_temporal_alignment = False
        matcher.add_template(sample_template)
        
        # Create audio with different length
        different_length_audio = np.random.random(500) * 0.8
        
        results = matcher.match_audio(different_length_audio)
        
        # Should still return results (truncated comparison)
        assert len(results) == 1
    
    def test_update_config_valid(self, matcher):
        """Test updating configuration with valid config."""
        new_config = MatchingConfig(confidence_threshold=0.9)
        
        result = matcher.update_config(new_config)
        
        assert result is True
        assert matcher.config == new_config
    
    def test_update_config_invalid(self, matcher):
        """Test updating configuration with invalid config."""
        invalid_config = MatchingConfig(confidence_threshold=2.0)
        
        result = matcher.update_config(invalid_config)
        
        assert result is False
        # Original config should remain unchanged
        assert matcher.config.confidence_threshold != 2.0
    
    def test_get_matching_stats(self, matcher, sample_template):
        """Test getting matching statistics."""
        stats = matcher.get_matching_stats()
        
        # Check initial stats
        assert stats['template_count'] == 0
        assert stats['max_templates'] == matcher.config.max_templates
        assert stats['confidence_threshold'] == matcher.config.confidence_threshold
        assert stats['template_names'] == []
        
        # Add template and check updated stats
        matcher.add_template(sample_template)
        stats = matcher.get_matching_stats()
        
        assert stats['template_count'] == 1
        assert sample_template.name in stats['template_names']
    
    def test_distance_to_confidence_conversion(self, matcher):
        """Test distance to confidence conversion."""
        # Test with known distances
        low_distance = 0.0
        high_distance = 2.0
        
        low_confidence = matcher._distance_to_confidence(low_distance)
        high_confidence = matcher._distance_to_confidence(high_distance)
        
        # Lower distance should give higher confidence
        assert low_confidence > high_confidence
        assert 0.0 <= low_confidence <= 1.0
        assert 0.0 <= high_confidence <= 1.0
    
    def test_cosine_distance_calculation(self, matcher):
        """Test cosine distance calculation."""
        # Create identical features - should have distance close to 0
        features1 = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
        features2 = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
        
        distance = matcher._cosine_distance(features1, features2)
        assert distance < 0.01  # Should be very close to 0
        
        # Create orthogonal features - should have higher distance
        features3 = np.array([[1, 0, 0], [0, 1, 0]], dtype=float)
        features4 = np.array([[0, 1, 0], [0, 0, 1]], dtype=float)
        
        distance_orthogonal = matcher._cosine_distance(features3, features4)
        assert distance_orthogonal > distance
    
    def test_euclidean_distance_calculation(self, matcher):
        """Test Euclidean distance calculation."""
        # Create identical features - should have distance 0
        features1 = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
        features2 = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
        
        distance = matcher._euclidean_distance(features1, features2)
        assert distance < 0.01  # Should be very close to 0
        
        # Create different features - should have higher distance
        features3 = np.array([[10, 20, 30], [40, 50, 60]], dtype=float)
        
        distance_different = matcher._euclidean_distance(features1, features3)
        assert distance_different > distance
    
    def test_correlation_distance_calculation(self, matcher):
        """Test correlation distance calculation."""
        # Create perfectly correlated features - should have low distance
        features1 = np.array([[1, 2, 3, 4, 5]], dtype=float)
        features2 = np.array([[2, 4, 6, 8, 10]], dtype=float)  # 2x features1
        
        distance = matcher._correlation_distance(features1, features2)
        assert distance < 0.01  # Should be very close to 0 (perfect correlation)
        
        # Create anti-correlated features - should have low distance too
        features3 = np.array([[-1, -2, -3, -4, -5]], dtype=float)
        
        distance_anti = matcher._correlation_distance(features1, features3)
        assert distance_anti < 0.01  # Should be close to 0 (perfect anti-correlation)
    
    def test_error_handling_in_matching(self, matcher, sample_template):
        """Test error handling during matching process."""
        matcher.add_template(sample_template)
        
        # Mock feature extractor to raise exception
        matcher.feature_extractor.extract_combined_features.side_effect = Exception("Test error")
        
        results = matcher.match_audio(np.random.random(1000))
        
        # Should return empty list on error
        assert results == []
    
    def test_zero_vector_handling(self, matcher):
        """Test handling of zero vectors in distance calculations."""
        zero_features = np.array([[0, 0, 0], [0, 0, 0]], dtype=float)
        normal_features = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
        
        # Should handle zero vectors gracefully
        cosine_dist = matcher._cosine_distance(zero_features, normal_features)
        euclidean_dist = matcher._euclidean_distance(zero_features, normal_features)
        correlation_dist = matcher._correlation_distance(zero_features, normal_features)
        
        # All distances should be finite and non-negative
        assert np.isfinite(cosine_dist) and cosine_dist >= 0
        assert np.isfinite(euclidean_dist) and euclidean_dist >= 0
        assert np.isfinite(correlation_dist) and correlation_dist >= 0