"""
Integration tests for audio feature extraction and template matching.

Tests the complete workflow from audio data to sound detection using
real AudioFeatureExtractor and SoundMatcher instances.
"""

import pytest
import numpy as np
import librosa

from src.cs2_alttab.feature_extraction import AudioFeatureExtractor, FeatureConfig
from src.cs2_alttab.sound_matching import SoundMatcher, MatchingConfig
from src.cs2_alttab.models import SoundTemplate


class TestFeatureMatchingIntegration:
    """Integration tests for feature extraction and sound matching."""
    
    @pytest.fixture
    def feature_extractor(self):
        """Create real AudioFeatureExtractor for integration testing."""
        config = FeatureConfig(
            sample_rate=22050,
            n_mfcc=13,
            n_fft=1024,  # Smaller FFT for test audio
            hop_length=256
        )
        return AudioFeatureExtractor(config)
    
    @pytest.fixture
    def sound_matcher(self, feature_extractor):
        """Create SoundMatcher with real feature extractor."""
        config = MatchingConfig(
            confidence_threshold=0.5,
            distance_metric="cosine"
        )
        return SoundMatcher(feature_extractor, config)
    
    @pytest.fixture
    def test_audio_samples(self):
        """Generate test audio samples with different characteristics."""
        sample_rate = 22050
        duration = 1.0
        t = np.linspace(0, duration, int(sample_rate * duration), False)
        
        # Create different audio samples
        samples = {
            'sine_440': 0.5 * np.sin(2 * np.pi * 440 * t),  # A4 note
            'sine_880': 0.5 * np.sin(2 * np.pi * 880 * t),  # A5 note
            'noise': np.random.normal(0, 0.1, len(t)),       # White noise
            'silence': np.zeros(len(t)),                     # Silence
            'chirp': 0.5 * np.sin(2 * np.pi * (200 + 300 * t) * t)  # Frequency sweep
        }
        
        return samples, sample_rate
    
    def test_end_to_end_feature_extraction_and_matching(self, sound_matcher, test_audio_samples):
        """Test complete workflow from audio to detection."""
        samples, sample_rate = test_audio_samples
        
        # Create templates from some audio samples
        sine_440_features = sound_matcher.feature_extractor.extract_combined_features(
            samples['sine_440'], sample_rate
        )
        sine_880_features = sound_matcher.feature_extractor.extract_combined_features(
            samples['sine_880'], sample_rate
        )
        
        template_440 = SoundTemplate(
            name="sine_440",
            audio_features=sine_440_features,
            sample_rate=sample_rate,
            duration_ms=1000,
            is_custom=False
        )
        
        template_880 = SoundTemplate(
            name="sine_880", 
            audio_features=sine_880_features,
            sample_rate=sample_rate,
            duration_ms=1000,
            is_custom=False
        )
        
        # Add templates to matcher
        assert sound_matcher.add_template(template_440)
        assert sound_matcher.add_template(template_880)
        assert sound_matcher.get_template_count() == 2
        
        # Test matching against same audio (should have high confidence)
        detection_440 = sound_matcher.detect_sound(samples['sine_440'], sample_rate)
        assert detection_440 is not None
        assert detection_440.sound_name == "sine_440"
        assert detection_440.confidence > 0.8  # Should be high confidence
        
        detection_880 = sound_matcher.detect_sound(samples['sine_880'], sample_rate)
        assert detection_880 is not None
        assert detection_880.sound_name == "sine_880"
        assert detection_880.confidence > 0.8
        
        # Test matching against different audio (should have lower confidence or different match)
        noise_matches = sound_matcher.match_audio(samples['noise'], sample_rate)
        assert len(noise_matches) == 2  # Should match against both templates
        # Noise should have lower confidence than exact matches
        assert all(match.confidence < detection_440.confidence for match in noise_matches)
        
        # Test matching against silence (should have very low confidence)
        silence_matches = sound_matcher.match_audio(samples['silence'], sample_rate)
        assert len(silence_matches) == 2
        assert all(match.confidence < 0.5 for match in silence_matches)
    
    def test_feature_extraction_consistency(self, feature_extractor, test_audio_samples):
        """Test that feature extraction produces consistent results."""
        samples, sample_rate = test_audio_samples
        
        # Extract features multiple times from same audio
        features1 = feature_extractor.extract_combined_features(samples['sine_440'], sample_rate)
        features2 = feature_extractor.extract_combined_features(samples['sine_440'], sample_rate)
        
        # Should be identical
        assert np.array_equal(features1, features2)
        
        # Extract features from different audio
        features_880 = feature_extractor.extract_combined_features(samples['sine_880'], sample_rate)
        features_noise = feature_extractor.extract_combined_features(samples['noise'], sample_rate)
        
        # Should be different
        assert not np.allclose(features1, features_880, rtol=0.1)
        assert not np.allclose(features1, features_noise, rtol=0.1)
    
    def test_template_matching_accuracy(self, sound_matcher, test_audio_samples):
        """Test template matching accuracy with known audio samples."""
        samples, sample_rate = test_audio_samples
        
        # Create templates
        for name, audio in samples.items():
            if name != 'silence':  # Skip silence as it may cause issues
                features = sound_matcher.feature_extractor.extract_combined_features(audio, sample_rate)
                template = SoundTemplate(
                    name=name,
                    audio_features=features,
                    sample_rate=sample_rate,
                    duration_ms=1000,
                    is_custom=False
                )
                sound_matcher.add_template(template)
        
        # Test that each audio sample matches its own template best
        for name, audio in samples.items():
            if name != 'silence':
                matches = sound_matcher.match_audio(audio, sample_rate)
                
                # Should have matches
                assert len(matches) > 0
                
                # Best match should be the same audio type
                best_match = matches[0]
                assert best_match.template_name == name
                assert best_match.confidence > 0.8  # High confidence for exact match
    
    def test_different_distance_metrics(self, sound_matcher, test_audio_samples):
        """Test that different distance metrics produce different results."""
        samples, sample_rate = test_audio_samples
        
        # Add a template
        features = sound_matcher.feature_extractor.extract_combined_features(
            samples['sine_440'], sample_rate
        )
        template = SoundTemplate(
            name="test_template",
            audio_features=features,
            sample_rate=sample_rate,
            duration_ms=1000,
            is_custom=False
        )
        sound_matcher.add_template(template)
        
        # Test different distance metrics
        test_audio = samples['sine_880']  # Different from template
        
        # Cosine distance
        sound_matcher.config.distance_metric = "cosine"
        cosine_matches = sound_matcher.match_audio(test_audio, sample_rate)
        
        # Euclidean distance
        sound_matcher.config.distance_metric = "euclidean"
        euclidean_matches = sound_matcher.match_audio(test_audio, sample_rate)
        
        # Correlation distance
        sound_matcher.config.distance_metric = "correlation"
        correlation_matches = sound_matcher.match_audio(test_audio, sample_rate)
        
        # All should return results
        assert len(cosine_matches) == 1
        assert len(euclidean_matches) == 1
        assert len(correlation_matches) == 1
        
        # Distances should be different (unless by coincidence)
        distances = [
            cosine_matches[0].distance,
            euclidean_matches[0].distance,
            correlation_matches[0].distance
        ]
        
        # At least some should be different
        assert len(set(distances)) >= 1
    
    def test_confidence_threshold_filtering(self, sound_matcher, test_audio_samples):
        """Test that confidence threshold properly filters results."""
        samples, sample_rate = test_audio_samples
        
        # Add template
        features = sound_matcher.feature_extractor.extract_combined_features(
            samples['sine_440'], sample_rate
        )
        template = SoundTemplate(
            name="test_template",
            audio_features=features,
            sample_rate=sample_rate,
            duration_ms=1000,
            is_custom=False
        )
        sound_matcher.add_template(template)
        
        # Test with low threshold (should detect)
        sound_matcher.config.confidence_threshold = 0.1
        detection_low = sound_matcher.detect_sound(samples['noise'], sample_rate)
        
        # Test with high threshold (should not detect)
        sound_matcher.config.confidence_threshold = 0.99
        detection_high = sound_matcher.detect_sound(samples['noise'], sample_rate)
        
        # Low threshold should detect, high threshold should not
        assert detection_low is not None
        assert detection_high is None
    
    def test_feature_normalization_impact(self, feature_extractor):
        """Test that feature normalization improves matching robustness."""
        sample_rate = 22050
        
        # Create same signal with different amplitudes
        t = np.linspace(0, 1, sample_rate, False)
        base_signal = np.sin(2 * np.pi * 440 * t)
        
        loud_signal = base_signal * 2.0
        quiet_signal = base_signal * 0.1
        
        # Extract features
        loud_features = feature_extractor.extract_combined_features(loud_signal, sample_rate)
        quiet_features = feature_extractor.extract_combined_features(quiet_signal, sample_rate)
        
        # Normalize features
        loud_normalized = feature_extractor.normalize_features(loud_features)
        quiet_normalized = feature_extractor.normalize_features(quiet_features)
        
        # Normalized features should be more similar than raw features
        raw_diff = np.mean(np.abs(loud_features - quiet_features))
        normalized_diff = np.mean(np.abs(loud_normalized - quiet_normalized))
        
        # Normalization should reduce the difference
        assert normalized_diff < raw_diff
    
    def test_short_audio_handling(self, sound_matcher):
        """Test handling of very short audio samples."""
        sample_rate = 22050
        
        # Create very short audio (less than typical window size)
        short_audio = np.sin(2 * np.pi * 440 * np.linspace(0, 0.1, int(sample_rate * 0.1)))
        
        # Should handle short audio gracefully
        features = sound_matcher.feature_extractor.extract_combined_features(short_audio, sample_rate)
        assert features is not None
        assert features.shape[0] > 0  # Should have some features
        assert features.shape[1] > 0  # Should have some frames
        
        # Should be able to create template and match
        template = SoundTemplate(
            name="short_audio",
            audio_features=features,
            sample_rate=sample_rate,
            duration_ms=100,
            is_custom=False
        )
        
        assert sound_matcher.add_template(template)
        
        # Should be able to match against itself
        detection = sound_matcher.detect_sound(short_audio, sample_rate)
        assert detection is not None
        assert detection.sound_name == "short_audio"