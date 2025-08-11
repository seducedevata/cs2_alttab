"""
Sound matching module for CS2 Audio Alt-Tab system.

This module provides template-based audio matching capabilities using
extracted audio features to detect CS2 voice lines and sound effects
with confidence scoring.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Any
import logging
from dataclasses import dataclass
from scipy.spatial.distance import cosine, euclidean
from scipy.stats import pearsonr
import time

from .models import SoundTemplate, AudioDetection
from .feature_extraction import AudioFeatureExtractor, FeatureConfig
from .feature_index import FeatureIndex

logger = logging.getLogger(__name__)


@dataclass
class MatchResult:
    """Result of template matching operation."""
    template_name: str
    confidence: float
    distance: float
    match_method: str
    processing_time_ms: float


@dataclass
class MatchingConfig:
    """Configuration for sound matching operations."""
    confidence_threshold: float = 0.8
    max_templates: int = 100
    distance_metric: str = "cosine"  # "cosine", "euclidean", "correlation"
    enable_temporal_alignment: bool = True
    temporal_tolerance: float = 0.1  # 10% tolerance for length differences
    
    def validate(self) -> bool:
        """Validate matching configuration."""
        return (
            0.0 <= self.confidence_threshold <= 1.0 and
            self.max_templates > 0 and
            self.distance_metric in ["cosine", "euclidean", "correlation"] and
            0.0 <= self.temporal_tolerance <= 1.0
        )


class SoundMatcher:
    """
    Template-based audio matching for CS2 sound detection.
    
    This class provides robust audio template matching using extracted
    audio features with confidence scoring and multiple distance metrics.
    """
    
    def __init__(self, feature_extractor: Optional[AudioFeatureExtractor] = None,
                 config: Optional[MatchingConfig] = None):
        """
        Initialize the sound matcher.
        
        Args:
            feature_extractor: Audio feature extractor instance
            config: Matching configuration. Uses defaults if None.
        """
        self.feature_extractor = feature_extractor or AudioFeatureExtractor()
        self.config = config or MatchingConfig()
        
        if not self.config.validate():
            raise ValueError("Invalid matching configuration")
        
        self.templates: Dict[str, SoundTemplate] = {}
        self._template_features_cache: Dict[str, np.ndarray] = {}
        self.feature_index = FeatureIndex()
        
        logger.info(f"SoundMatcher initialized with config: {self.config}")
    
    def add_template(self, template: SoundTemplate) -> bool:
        """
        Add a sound template for matching.
        
        Args:
            template: SoundTemplate to add
            
        Returns:
            True if template was added successfully, False otherwise
        """
        try:
            # Validate template
            validation_errors = template.validate()
            if validation_errors:
                logger.error(f"Template validation failed: {validation_errors}")
                return False
            
            # Check template limit
            if len(self.templates) >= self.config.max_templates:
                logger.warning(f"Maximum template limit ({self.config.max_templates}) reached")
                return False
            
            # Store template and cache normalized features
            self.templates[template.name] = template
            normalized_features = self.feature_extractor.normalize_features(template.audio_features)
            self._template_features_cache[template.name] = normalized_features
            self.feature_index.add_template(template)
            
            logger.info(f"Added template '{template.name}' with features shape: {template.audio_features.shape}")
            return True
            
        except Exception as e:
            logger.error(f"Error adding template '{template.name}': {e}")
            return False
    
    def remove_template(self, template_name: str) -> bool:
        """
        Remove a sound template.
        
        Args:
            template_name: Name of template to remove
            
        Returns:
            True if template was removed, False if not found
        """
        if template_name in self.templates:
            del self.templates[template_name]
            if template_name in self._template_features_cache:
                del self._template_features_cache[template_name]
            self.feature_index.remove_template(template_name)
            logger.info(f"Removed template '{template_name}'")
            return True
        
        logger.warning(f"Template '{template_name}' not found for removal")
        return False
    
    def get_template_count(self) -> int:
        """Get the number of loaded templates."""
        return len(self.templates)
    
    def list_templates(self) -> List[str]:
        """Get list of template names."""
        return list(self.templates.keys())
    
    def match_audio(self, audio_data: np.ndarray, 
                   sample_rate: Optional[int] = None) -> List[MatchResult]:
        """
        Match audio data against all loaded templates.
        
        Args:
            audio_data: Audio signal to match
            sample_rate: Sample rate of audio data
            
        Returns:
            List of match results sorted by confidence (highest first)
        """
        if len(self.templates) == 0:
            logger.warning("No templates loaded for matching")
            return []
        
        start_time = time.time()
        
        try:
            # Extract features from input audio
            input_features = self.feature_extractor.extract_combined_features(
                audio_data, sample_rate
            )
            normalized_input = self.feature_extractor.normalize_features(input_features)
            
            distances, indices = self.feature_index.find_nearest(normalized_input.T)

            if distances is None:
                return []

            results = []
            
            # Process the results from the feature index
            for i in range(len(distances)):
                distance = distances[i]
                index = indices[i]
                
                # Find which template this feature belongs to
                template_name = None
                cumulative_frames = 0
                for t in self.feature_index.templates:
                    num_frames = t.audio_features.shape[1]
                    if index < cumulative_frames + num_frames:
                        template_name = t.name
                        break
                    cumulative_frames += num_frames

                if template_name:
                    confidence = self._distance_to_confidence(distance)
                    processing_time = (time.time() - start_time) * 1000
                    results.append(MatchResult(
                        template_name=template_name,
                        confidence=confidence,
                        distance=distance,
                        match_method="kdtree",
                        processing_time_ms=processing_time
                    ))

            # Sort by confidence (highest first)
            results.sort(key=lambda x: x.confidence, reverse=True)
            
            processing_time = (time.time() - start_time) * 1000
            logger.debug(f"Matched audio against {len(self.templates)} templates in {processing_time:.2f}ms")
            
            return results
            
        except Exception as e:
            logger.error(f"Error matching audio: {e}")
            return []
    
    def _match_single_template(self, input_features: np.ndarray, 
                              template_name: str, template: SoundTemplate) -> Optional[MatchResult]:
        """
        Match input features against a single template.
        
        Args:
            input_features: Normalized input features
            template_name: Name of template
            template: Template to match against
            
        Returns:
            MatchResult if matching succeeds, None otherwise
        """
        start_time = time.time()
        
        try:
            template_features = self._template_features_cache[template_name]
            
            # Check if temporal alignment is needed
            if self.config.enable_temporal_alignment:
                distance, confidence = self._compute_aligned_distance(
                    input_features, template_features
                )
            else:
                distance, confidence = self._compute_direct_distance(
                    input_features, template_features
                )
            
            processing_time = (time.time() - start_time) * 1000
            
            return MatchResult(
                template_name=template_name,
                confidence=confidence,
                distance=distance,
                match_method=self.config.distance_metric,
                processing_time_ms=processing_time
            )
            
        except Exception as e:
            logger.error(f"Error in single template matching: {e}")
            return None
    
    def _compute_aligned_distance(self, input_features: np.ndarray, 
                                 template_features: np.ndarray) -> Tuple[float, float]:
        """
        Compute distance with temporal alignment for different length sequences.
        
        Args:
            input_features: Input feature matrix
            template_features: Template feature matrix
            
        Returns:
            Tuple of (distance, confidence)
        """
        input_frames = input_features.shape[1]
        template_frames = template_features.shape[1]
        
        # If lengths are similar, use direct comparison
        length_ratio = min(input_frames, template_frames) / max(input_frames, template_frames)
        if length_ratio >= (1.0 - self.config.temporal_tolerance):
            return self._compute_direct_distance(input_features, template_features)
        
        # For different lengths, use sliding window approach
        min_frames = min(input_frames, template_frames)
        max_frames = max(input_frames, template_frames)
        
        if input_frames > template_frames:
            longer_features = input_features
            shorter_features = template_features
        else:
            longer_features = template_features
            shorter_features = input_features
        
        best_distance = float('inf')
        
        # Slide shorter sequence over longer sequence
        for start_idx in range(max_frames - min_frames + 1):
            end_idx = start_idx + min_frames
            segment = longer_features[:, start_idx:end_idx]
            
            distance = self._compute_feature_distance(shorter_features, segment)
            if distance < best_distance:
                best_distance = distance
        
        confidence = self._distance_to_confidence(best_distance)
        return best_distance, confidence
    
    def _compute_direct_distance(self, input_features: np.ndarray, 
                                template_features: np.ndarray) -> Tuple[float, float]:
        """
        Compute distance between features of similar length.
        
        Args:
            input_features: Input feature matrix
            template_features: Template feature matrix
            
        Returns:
            Tuple of (distance, confidence)
        """
        # Ensure same number of frames by truncating to minimum
        min_frames = min(input_features.shape[1], template_features.shape[1])
        input_truncated = input_features[:, :min_frames]
        template_truncated = template_features[:, :min_frames]
        
        distance = self._compute_feature_distance(input_truncated, template_truncated)
        confidence = self._distance_to_confidence(distance)
        
        return distance, confidence
    
    def _compute_feature_distance(self, features1: np.ndarray, 
                                 features2: np.ndarray) -> float:
        """
        Compute distance between two feature matrices.
        
        Args:
            features1: First feature matrix
            features2: Second feature matrix
            
        Returns:
            Distance value
        """
        if self.config.distance_metric == "cosine":
            return self._cosine_distance(features1, features2)
        elif self.config.distance_metric == "euclidean":
            return self._euclidean_distance(features1, features2)
        elif self.config.distance_metric == "correlation":
            return self._correlation_distance(features1, features2)
        else:
            raise ValueError(f"Unknown distance metric: {self.config.distance_metric}")
    
    def _cosine_distance(self, features1: np.ndarray, features2: np.ndarray) -> float:
        """Compute average cosine distance between feature vectors."""
        distances = []
        for i in range(features1.shape[0]):
            vec1 = features1[i, :].flatten()
            vec2 = features2[i, :].flatten()
            
            # Handle zero vectors
            if np.allclose(vec1, 0) or np.allclose(vec2, 0):
                distances.append(1.0)
            else:
                distances.append(cosine(vec1, vec2))
        
        return np.mean(distances)
    
    def _euclidean_distance(self, features1: np.ndarray, features2: np.ndarray) -> float:
        """Compute normalized Euclidean distance between feature matrices."""
        diff = features1 - features2
        distance = np.sqrt(np.mean(diff ** 2))
        
        # Normalize by feature magnitude for scale invariance
        magnitude = np.sqrt(np.mean(features1 ** 2) + np.mean(features2 ** 2))
        if magnitude > 0:
            distance = distance / magnitude
        
        return distance
    
    def _correlation_distance(self, features1: np.ndarray, features2: np.ndarray) -> float:
        """Compute correlation-based distance between feature matrices."""
        correlations = []
        
        for i in range(features1.shape[0]):
            vec1 = features1[i, :].flatten()
            vec2 = features2[i, :].flatten()
            
            # Compute Pearson correlation
            if np.std(vec1) > 0 and np.std(vec2) > 0:
                corr, _ = pearsonr(vec1, vec2)
                # Convert correlation to distance (1 - |correlation|)
                correlations.append(1.0 - abs(corr))
            else:
                correlations.append(1.0)
        
        return np.mean(correlations)
    
    def _distance_to_confidence(self, distance: float) -> float:
        """
        Convert distance to confidence score.
        
        Args:
            distance: Distance value
            
        Returns:
            Confidence score between 0 and 1
        """
        # Use exponential decay to convert distance to confidence
        # Lower distance = higher confidence
        confidence = np.exp(-distance * 2.0)
        return np.clip(confidence, 0.0, 1.0)
    
    def get_best_match(self, audio_data: np.ndarray, 
                      sample_rate: Optional[int] = None) -> Optional[MatchResult]:
        """
        Get the best matching template for audio data.
        
        Args:
            audio_data: Audio signal to match
            sample_rate: Sample rate of audio data
            
        Returns:
            Best match result or None if no matches above threshold
        """
        matches = self.match_audio(audio_data, sample_rate)
        
        if matches and matches[0].confidence >= self.config.confidence_threshold:
            return matches[0]
        
        return None
    
    def detect_sound(self, audio_data: np.ndarray, 
                    sample_rate: Optional[int] = None) -> Optional[AudioDetection]:
        """
        Detect CS2 sounds in audio data and create AudioDetection.
        
        Args:
            audio_data: Audio signal to analyze
            sample_rate: Sample rate of audio data
            
        Returns:
            AudioDetection if sound detected above threshold, None otherwise
        """
        best_match = self.get_best_match(audio_data, sample_rate)
        
        if best_match:
            from datetime import datetime
            
            detection = AudioDetection(
                sound_name=best_match.template_name,
                confidence=best_match.confidence,
                timestamp=datetime.now(),
                audio_chunk=audio_data.copy(),
                triggered_action=False  # Will be set by action controller
            )
            
            logger.info(f"Detected sound '{best_match.template_name}' with confidence {best_match.confidence:.3f}")
            return detection
        
        return None
    
    def update_config(self, new_config: MatchingConfig) -> bool:
        """
        Update matching configuration.
        
        Args:
            new_config: New configuration to apply
            
        Returns:
            True if config updated successfully, False otherwise
        """
        if not new_config.validate():
            logger.error("Invalid matching configuration provided")
            return False
        
        self.config = new_config
        logger.info(f"Updated matching configuration: {self.config}")
        return True
    
    def get_matching_stats(self) -> Dict[str, Any]:
        """
        Get statistics about current matching setup.
        
        Returns:
            Dictionary containing matching statistics
        """
        return {
            'template_count': len(self.templates),
            'max_templates': self.config.max_templates,
            'confidence_threshold': self.config.confidence_threshold,
            'distance_metric': self.config.distance_metric,
            'temporal_alignment_enabled': self.config.enable_temporal_alignment,
            'template_names': list(self.templates.keys())
        }