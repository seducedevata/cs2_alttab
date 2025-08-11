"""
Audio feature extraction module for CS2 Audio Alt-Tab system.

This module provides audio feature extraction capabilities using MFCC
(Mel-Frequency Cepstral Coefficients) and spectral features for robust
audio template matching and sound recognition.
"""

import numpy as np
import librosa
from typing import Tuple, Optional, Dict, Any
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class FeatureConfig:
    """Configuration for audio feature extraction."""
    sample_rate: int = 22050
    n_mfcc: int = 13
    n_fft: int = 2048
    hop_length: int = 512
    n_mels: int = 128
    fmin: float = 0.0
    fmax: Optional[float] = None
    
    def validate(self) -> bool:
        """Validate feature extraction configuration."""
        return (
            self.sample_rate > 0 and
            self.n_mfcc > 0 and
            self.n_fft > 0 and
            self.hop_length > 0 and
            self.n_mels > 0 and
            self.fmin >= 0.0 and
            (self.fmax is None or self.fmax > self.fmin)
        )


class AudioFeatureExtractor:
    """
    Extracts audio features for template matching and sound recognition.
    
    This class provides methods to extract MFCC and spectral features from
    audio data, which are used for robust audio template matching in the
    CS2 sound detection system.
    """
    
    def __init__(self, config: Optional[FeatureConfig] = None):
        """
        Initialize the audio feature extractor.
        
        Args:
            config: Feature extraction configuration. Uses defaults if None.
        """
        self.config = config or FeatureConfig()
        
        if not self.config.validate():
            raise ValueError("Invalid feature extraction configuration")
        
        logger.info(f"AudioFeatureExtractor initialized with config: {self.config}")
    
    def extract_mfcc_features(self, audio_data: np.ndarray, 
                             sample_rate: Optional[int] = None) -> np.ndarray:
        """
        Extract MFCC features from audio data.
        
        MFCC features are particularly effective for speech and voice recognition,
        making them ideal for detecting CS2 voice lines.
        
        Args:
            audio_data: Audio signal as numpy array
            sample_rate: Sample rate of audio data. Uses config default if None.
            
        Returns:
            MFCC feature matrix of shape (n_mfcc, n_frames)
            
        Raises:
            ValueError: If audio data is invalid
        """
        if audio_data is None or len(audio_data) == 0:
            raise ValueError("Audio data cannot be empty")
        
        sr = sample_rate or self.config.sample_rate
        
        try:
            # Ensure audio is mono and normalized
            if len(audio_data.shape) > 1:
                audio_data = np.mean(audio_data, axis=1)
            
            # Normalize audio to [-1, 1] range
            if np.max(np.abs(audio_data)) > 0:
                audio_data = audio_data / np.max(np.abs(audio_data))
            
            # Extract MFCC features
            mfcc = librosa.feature.mfcc(
                y=audio_data,
                sr=sr,
                n_mfcc=self.config.n_mfcc,
                n_fft=self.config.n_fft,
                hop_length=self.config.hop_length,
                n_mels=self.config.n_mels,
                fmin=self.config.fmin,
                fmax=self.config.fmax
            )
            
            # Apply delta features for temporal information
            # Handle short sequences by adjusting delta width
            n_frames = mfcc.shape[1]
            delta_width = min(9, n_frames) if n_frames >= 3 else 3
            
            if n_frames >= 3:
                delta_mfcc = librosa.feature.delta(mfcc, width=delta_width)
                delta2_mfcc = librosa.feature.delta(mfcc, order=2, width=delta_width)
            else:
                # For very short sequences, use zero padding
                delta_mfcc = np.zeros_like(mfcc)
                delta2_mfcc = np.zeros_like(mfcc)
            
            # Combine MFCC with delta features
            features = np.vstack([mfcc, delta_mfcc, delta2_mfcc])
            
            logger.debug(f"Extracted MFCC features with shape: {features.shape}")
            return features
            
        except Exception as e:
            logger.error(f"Error extracting MFCC features: {e}")
            raise ValueError(f"Failed to extract MFCC features: {e}")
    
    def extract_spectral_features(self, audio_data: np.ndarray,
                                 sample_rate: Optional[int] = None) -> Dict[str, np.ndarray]:
        """
        Extract spectral features from audio data.
        
        Spectral features provide complementary information to MFCC features
        and can help distinguish between different types of sounds.
        
        Args:
            audio_data: Audio signal as numpy array
            sample_rate: Sample rate of audio data. Uses config default if None.
            
        Returns:
            Dictionary containing various spectral features
            
        Raises:
            ValueError: If audio data is invalid
        """
        if audio_data is None or len(audio_data) == 0:
            raise ValueError("Audio data cannot be empty")
        
        sr = sample_rate or self.config.sample_rate
        
        try:
            # Ensure audio is mono and normalized
            if len(audio_data.shape) > 1:
                audio_data = np.mean(audio_data, axis=1)
            
            if np.max(np.abs(audio_data)) > 0:
                audio_data = audio_data / np.max(np.abs(audio_data))
            
            # Extract various spectral features
            features = {}
            
            # Spectral centroid - indicates where the "center of mass" of the spectrum is
            features['spectral_centroid'] = librosa.feature.spectral_centroid(
                y=audio_data, sr=sr, hop_length=self.config.hop_length
            )
            
            # Spectral rolloff - frequency below which 85% of energy is contained
            features['spectral_rolloff'] = librosa.feature.spectral_rolloff(
                y=audio_data, sr=sr, hop_length=self.config.hop_length
            )
            
            # Zero crossing rate - indicates how often the signal changes sign
            features['zero_crossing_rate'] = librosa.feature.zero_crossing_rate(
                y=audio_data, hop_length=self.config.hop_length
            )
            
            # Spectral bandwidth - width of the spectrum
            features['spectral_bandwidth'] = librosa.feature.spectral_bandwidth(
                y=audio_data, sr=sr, hop_length=self.config.hop_length
            )
            
            # RMS energy - root mean square energy
            features['rms_energy'] = librosa.feature.rms(
                y=audio_data, hop_length=self.config.hop_length
            )
            
            logger.debug(f"Extracted spectral features: {list(features.keys())}")
            return features
            
        except Exception as e:
            logger.error(f"Error extracting spectral features: {e}")
            raise ValueError(f"Failed to extract spectral features: {e}")
    
    def extract_combined_features(self, audio_data: np.ndarray,
                                 sample_rate: Optional[int] = None) -> np.ndarray:
        """
        Extract combined MFCC and spectral features for comprehensive audio analysis.
        
        This method combines MFCC features with key spectral features to create
        a robust feature vector for audio template matching.
        
        Args:
            audio_data: Audio signal as numpy array
            sample_rate: Sample rate of audio data. Uses config default if None.
            
        Returns:
            Combined feature matrix suitable for template matching
            
        Raises:
            ValueError: If audio data is invalid
        """
        try:
            # Extract MFCC features
            mfcc_features = self.extract_mfcc_features(audio_data, sample_rate)
            
            # Extract spectral features
            spectral_features = self.extract_spectral_features(audio_data, sample_rate)
            
            # Combine key spectral features with MFCC
            combined_spectral = np.vstack([
                spectral_features['spectral_centroid'],
                spectral_features['spectral_rolloff'],
                spectral_features['zero_crossing_rate'],
                spectral_features['spectral_bandwidth'],
                spectral_features['rms_energy']
            ])
            
            # Ensure both feature sets have the same number of frames
            min_frames = min(mfcc_features.shape[1], combined_spectral.shape[1])
            mfcc_features = mfcc_features[:, :min_frames]
            combined_spectral = combined_spectral[:, :min_frames]
            
            # Combine all features
            combined_features = np.vstack([mfcc_features, combined_spectral])
            
            logger.debug(f"Combined features shape: {combined_features.shape}")
            return combined_features
            
        except Exception as e:
            logger.error(f"Error extracting combined features: {e}")
            raise ValueError(f"Failed to extract combined features: {e}")
    
    def normalize_features(self, features: np.ndarray) -> np.ndarray:
        """
        Normalize features for consistent template matching.
        
        Applies z-score normalization to ensure features have zero mean
        and unit variance, improving template matching robustness.
        
        Args:
            features: Feature matrix to normalize
            
        Returns:
            Normalized feature matrix
        """
        if features is None or features.size == 0:
            raise ValueError("Features cannot be empty")
        
        try:
            # Apply z-score normalization along feature dimension
            mean = np.mean(features, axis=1, keepdims=True)
            std = np.std(features, axis=1, keepdims=True)
            
            # Avoid division by zero
            std = np.where(std == 0, 1, std)
            
            normalized = (features - mean) / std
            
            logger.debug(f"Normalized features with mean: {np.mean(normalized):.4f}, std: {np.std(normalized):.4f}")
            return normalized
            
        except Exception as e:
            logger.error(f"Error normalizing features: {e}")
            raise ValueError(f"Failed to normalize features: {e}")
    
    def compute_feature_statistics(self, features: np.ndarray) -> Dict[str, float]:
        """
        Compute statistical summary of extracted features.
        
        Useful for debugging and understanding feature characteristics.
        
        Args:
            features: Feature matrix to analyze
            
        Returns:
            Dictionary containing feature statistics
        """
        if features is None or features.size == 0:
            return {}
        
        try:
            stats = {
                'mean': float(np.mean(features)),
                'std': float(np.std(features)),
                'min': float(np.min(features)),
                'max': float(np.max(features)),
                'shape': features.shape,
                'n_features': features.shape[0] if len(features.shape) > 1 else 1,
                'n_frames': features.shape[1] if len(features.shape) > 1 else features.shape[0]
            }
            
            return stats
            
        except Exception as e:
            logger.error(f"Error computing feature statistics: {e}")
            return {}