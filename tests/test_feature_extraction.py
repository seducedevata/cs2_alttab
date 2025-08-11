"""
Unit tests for audio feature extraction module.

Tests the AudioFeatureExtractor class with various audio samples
to verify MFCC and spectral feature extraction accuracy.
"""

import pytest
import numpy as np
import librosa
from unittest.mock import patch, MagicMock

from src.cs2_alttab.feature_extraction import (
    AudioFeatureExtractor, FeatureConfig
)


class TestFeatureConfig:
    """Test FeatureConfig dataclass."""
    
    def test_default_config_valid(self):
        """Test that default configuration is valid."""
        config = FeatureConfig()
        assert config.validate()
    
    def test_invalid_sample_rate(self):
        """Test validation with invalid sample rate."""
        config = FeatureConfig(sample_rate=0)
        assert not config.validate()
        
        config = FeatureConfig(sample_rate=-1000)
        assert not config.validate()
    
    def test_invalid_mfcc_count(self):
        """Test validation with invalid MFCC count."""
        config = FeatureConfig(n_mfcc=0)
        assert not config.validate()
        
        config = FeatureConfig(n_mfcc=-5)
        assert not config.validate()
    
    def test_invalid_frequency_range(self):
        """Test validation with invalid frequency range."""
        config = FeatureConfig(fmin=-10.0)
        assert not config.validate()
        
        config = FeatureConfig(fmin=1000.0, fmax=500.0)
        assert not config.validate()
    
    def test_valid_custom_config(self):
        """Test validation with valid custom configuration."""
        config = FeatureConfig(
            sample_rate=44100,
            n_mfcc=20,
            n_fft=4096,
            hop_length=1024,
            fmax=8000.0
        )
        assert config.validate()


class TestAudioFeatureExtractor:
    """Test AudioFeatureExtractor class."""
    
    @pytest.fixture
    def extractor(self):
        """Create AudioFeatureExtractor instance for testing."""
        return AudioFeatureExtractor()
    
    @pytest.fixture
    def sample_audio(self):
        """Generate sample audio data for testing."""
        # Generate a simple sine wave
        duration = 1.0  # 1 second
        sample_rate = 22050
        frequency = 440.0  # A4 note
        
        t = np.linspace(0, duration, int(sample_rate * duration), False)
        audio = 0.5 * np.sin(2 * np.pi * frequency * t)
        
        return audio, sample_rate
    
    @pytest.fixture
    def noise_audio(self):
        """Generate noise audio data for testing."""
        sample_rate = 22050
        duration = 0.5
        samples = int(sample_rate * duration)
        
        # Generate white noise
        audio = np.random.normal(0, 0.1, samples)
        
        return audio, sample_rate
    
    def test_initialization_default_config(self):
        """Test extractor initialization with default config."""
        extractor = AudioFeatureExtractor()
        assert extractor.config is not None
        assert extractor.config.validate()
    
    def test_initialization_custom_config(self):
        """Test extractor initialization with custom config."""
        config = FeatureConfig(n_mfcc=20, sample_rate=44100)
        extractor = AudioFeatureExtractor(config)
        assert extractor.config == config
    
    def test_initialization_invalid_config(self):
        """Test extractor initialization with invalid config."""
        config = FeatureConfig(sample_rate=0)
        with pytest.raises(ValueError, match="Invalid feature extraction configuration"):
            AudioFeatureExtractor(config)
    
    def test_extract_mfcc_features_valid_audio(self, extractor, sample_audio):
        """Test MFCC feature extraction with valid audio."""
        audio, sr = sample_audio
        features = extractor.extract_mfcc_features(audio, sr)
        
        # Check output shape - should be (n_mfcc * 3, n_frames) due to delta features
        expected_features = extractor.config.n_mfcc * 3  # MFCC + delta + delta2
        assert features.shape[0] == expected_features
        assert features.shape[1] > 0  # Should have some frames
        
        # Check that features are finite
        assert np.all(np.isfinite(features))
    
    def test_extract_mfcc_features_empty_audio(self, extractor):
        """Test MFCC feature extraction with empty audio."""
        with pytest.raises(ValueError, match="Audio data cannot be empty"):
            extractor.extract_mfcc_features(np.array([]))
        
        with pytest.raises(ValueError, match="Audio data cannot be empty"):
            extractor.extract_mfcc_features(None)
    
    def test_extract_mfcc_features_stereo_audio(self, extractor):
        """Test MFCC feature extraction with stereo audio."""
        # Create stereo audio (2 channels)
        mono_audio = np.random.random(1000)
        stereo_audio = np.column_stack([mono_audio, mono_audio * 0.8])
        
        features = extractor.extract_mfcc_features(stereo_audio)
        
        # Should handle stereo by converting to mono
        assert features.shape[0] == extractor.config.n_mfcc * 3
        assert np.all(np.isfinite(features))
    
    def test_extract_mfcc_features_normalization(self, extractor):
        """Test that audio normalization works correctly."""
        # Create audio with large amplitude
        large_audio = np.random.random(1000) * 1000
        features_large = extractor.extract_mfcc_features(large_audio)
        
        # Create same audio with small amplitude
        small_audio = large_audio / 1000
        features_small = extractor.extract_mfcc_features(small_audio)
        
        # Features should be similar due to normalization
        # (allowing for some numerical differences)
        assert np.allclose(features_large, features_small, rtol=0.1)
    
    def test_extract_spectral_features_valid_audio(self, extractor, sample_audio):
        """Test spectral feature extraction with valid audio."""
        audio, sr = sample_audio
        features = extractor.extract_spectral_features(audio, sr)
        
        # Check that all expected features are present
        expected_features = [
            'spectral_centroid', 'spectral_rolloff', 'zero_crossing_rate',
            'spectral_bandwidth', 'rms_energy'
        ]
        
        for feature_name in expected_features:
            assert feature_name in features
            assert features[feature_name].shape[0] == 1  # Single feature per frame
            assert features[feature_name].shape[1] > 0  # Should have frames
            assert np.all(np.isfinite(features[feature_name]))
    
    def test_extract_spectral_features_empty_audio(self, extractor):
        """Test spectral feature extraction with empty audio."""
        with pytest.raises(ValueError, match="Audio data cannot be empty"):
            extractor.extract_spectral_features(np.array([]))
    
    def test_extract_combined_features(self, extractor, sample_audio):
        """Test combined feature extraction."""
        audio, sr = sample_audio
        features = extractor.extract_combined_features(audio, sr)
        
        # Should combine MFCC (13*3=39) + spectral features (5) = 44 features
        expected_features = extractor.config.n_mfcc * 3 + 5
        assert features.shape[0] == expected_features
        assert features.shape[1] > 0
        assert np.all(np.isfinite(features))
    
    def test_normalize_features_valid_input(self, extractor):
        """Test feature normalization with valid input."""
        # Create test features with known statistics
        features = np.array([
            [1, 2, 3, 4, 5],
            [10, 20, 30, 40, 50],
            [100, 200, 300, 400, 500]
        ], dtype=float)
        
        normalized = extractor.normalize_features(features)
        
        # Check that each row (feature) has approximately zero mean and unit variance
        for i in range(normalized.shape[0]):
            row_mean = np.mean(normalized[i, :])
            row_std = np.std(normalized[i, :])
            
            assert abs(row_mean) < 1e-10  # Should be very close to zero
            assert abs(row_std - 1.0) < 1e-10  # Should be very close to 1
    
    def test_normalize_features_zero_variance(self, extractor):
        """Test feature normalization with zero variance features."""
        # Create features with zero variance (constant values)
        features = np.array([
            [5, 5, 5, 5, 5],
            [1, 2, 3, 4, 5],
        ], dtype=float)
        
        normalized = extractor.normalize_features(features)
        
        # First row should remain constant (zero variance case)
        assert np.all(normalized[0, :] == 0)  # (5-5)/1 = 0
        
        # Second row should be normalized
        assert abs(np.mean(normalized[1, :])) < 1e-10
        assert abs(np.std(normalized[1, :]) - 1.0) < 1e-10
    
    def test_normalize_features_empty_input(self, extractor):
        """Test feature normalization with empty input."""
        with pytest.raises(ValueError, match="Features cannot be empty"):
            extractor.normalize_features(np.array([]))
        
        with pytest.raises(ValueError, match="Features cannot be empty"):
            extractor.normalize_features(None)
    
    def test_compute_feature_statistics(self, extractor, sample_audio):
        """Test feature statistics computation."""
        audio, sr = sample_audio
        features = extractor.extract_mfcc_features(audio, sr)
        stats = extractor.compute_feature_statistics(features)
        
        # Check that all expected statistics are present
        expected_keys = ['mean', 'std', 'min', 'max', 'shape', 'n_features', 'n_frames']
        for key in expected_keys:
            assert key in stats
        
        # Check that statistics make sense
        assert stats['min'] <= stats['mean'] <= stats['max']
        assert stats['std'] >= 0
        assert stats['shape'] == features.shape
        assert stats['n_features'] == features.shape[0]
        assert stats['n_frames'] == features.shape[1]
    
    def test_compute_feature_statistics_empty_input(self, extractor):
        """Test feature statistics with empty input."""
        stats = extractor.compute_feature_statistics(np.array([]))
        assert stats == {}
        
        stats = extractor.compute_feature_statistics(None)
        assert stats == {}
    
    @patch('librosa.feature.mfcc')
    def test_mfcc_extraction_error_handling(self, mock_mfcc, extractor):
        """Test error handling in MFCC extraction."""
        mock_mfcc.side_effect = Exception("Librosa error")
        
        audio = np.random.random(1000)
        with pytest.raises(ValueError, match="Failed to extract MFCC features"):
            extractor.extract_mfcc_features(audio)
    
    @patch('librosa.feature.spectral_centroid')
    def test_spectral_extraction_error_handling(self, mock_spectral, extractor):
        """Test error handling in spectral feature extraction."""
        mock_spectral.side_effect = Exception("Librosa error")
        
        audio = np.random.random(1000)
        with pytest.raises(ValueError, match="Failed to extract spectral features"):
            extractor.extract_spectral_features(audio)
    
    def test_different_audio_types(self, extractor):
        """Test feature extraction with different types of audio."""
        sample_rate = 22050
        
        # Test with sine wave
        t = np.linspace(0, 1, sample_rate)
        sine_wave = np.sin(2 * np.pi * 440 * t)
        sine_features = extractor.extract_mfcc_features(sine_wave, sample_rate)
        
        # Test with noise
        noise = np.random.normal(0, 0.1, sample_rate)
        noise_features = extractor.extract_mfcc_features(noise, sample_rate)
        
        # Test with silence
        silence = np.zeros(sample_rate)
        silence_features = extractor.extract_mfcc_features(silence, sample_rate)
        
        # All should produce valid features but with different characteristics
        assert sine_features.shape[0] == noise_features.shape[0] == silence_features.shape[0]
        assert np.all(np.isfinite(sine_features))
        assert np.all(np.isfinite(noise_features))
        assert np.all(np.isfinite(silence_features))
        
        # Features should be different for different audio types
        assert not np.allclose(sine_features, noise_features, rtol=0.1)
        assert not np.allclose(sine_features, silence_features, rtol=0.1)
    
    def test_feature_consistency(self, extractor):
        """Test that feature extraction is consistent for the same input."""
        audio = np.random.random(1000)
        
        features1 = extractor.extract_mfcc_features(audio)
        features2 = extractor.extract_mfcc_features(audio)
        
        # Should produce identical results for same input
        assert np.array_equal(features1, features2)
    
    def test_different_sample_rates(self, extractor):
        """Test feature extraction with different sample rates."""
        # Create same signal at different sample rates
        duration = 1.0
        frequency = 440.0
        
        sr1 = 22050
        sr2 = 44100
        
        t1 = np.linspace(0, duration, int(sr1 * duration), False)
        t2 = np.linspace(0, duration, int(sr2 * duration), False)
        
        audio1 = np.sin(2 * np.pi * frequency * t1)
        audio2 = np.sin(2 * np.pi * frequency * t2)
        
        features1 = extractor.extract_mfcc_features(audio1, sr1)
        features2 = extractor.extract_mfcc_features(audio2, sr2)
        
        # Features should have same number of MFCC coefficients
        assert features1.shape[0] == features2.shape[0]
        
        # But may have different number of frames due to different sample rates
        # This is expected behavior