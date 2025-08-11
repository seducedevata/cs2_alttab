"""
Sound recognition engine for CS2 Audio Alt-Tab system.

This module provides the SoundRecognitionEngine class that orchestrates
audio processing, template matching, and detection filtering to provide
robust CS2 sound detection with duplicate prevention.
"""

import numpy as np
import logging
from typing import List, Optional, Dict, Any, Callable
from datetime import datetime
import asyncio
from dataclasses import dataclass

from .models import AudioDetection, SoundTemplate
from .feature_extraction import AudioFeatureExtractor, FeatureConfig
from .sound_matching import SoundMatcher, MatchingConfig
from .template_database import TemplateDatabase
from .detection_filter import DetectionFilter, FilterConfig

logger = logging.getLogger(__name__)


@dataclass
class RecognitionConfig:
    """Configuration for sound recognition engine."""
    # Feature extraction settings
    feature_config: Optional[FeatureConfig] = None
    
    # Matching settings
    matching_config: Optional[MatchingConfig] = None
    
    # Filtering settings
    filter_config: Optional[FilterConfig] = None
    
    # Processing settings
    chunk_size_ms: int = 100  # Process audio in 100ms chunks
    overlap_ms: int = 50      # 50ms overlap between chunks
    max_processing_time_ms: int = 50  # Maximum time to process each chunk
    
    # Detection settings
    enable_multi_template_matching: bool = True
    require_consecutive_detections: int = 1  # Number of consecutive detections required
    
    def validate(self) -> bool:
        """Validate recognition configuration."""
        return (
            self.chunk_size_ms > 0 and
            self.overlap_ms >= 0 and
            self.overlap_ms < self.chunk_size_ms and
            self.max_processing_time_ms > 0 and
            self.require_consecutive_detections > 0
        )


class SoundRecognitionEngine:
    """
    Complete sound recognition engine for CS2 audio detection.
    
    This class orchestrates the entire sound recognition pipeline from
    raw audio input to filtered detection results, integrating feature
    extraction, template matching, and duplicate detection filtering.
    """
    
    def __init__(self, config: Optional[RecognitionConfig] = None):
        """
        Initialize the sound recognition engine.
        
        Args:
            config: Recognition configuration. Uses defaults if None.
        """
        self.config = config or RecognitionConfig()
        
        if not self.config.validate():
            raise ValueError("Invalid recognition configuration")
        
        # Initialize components
        self.feature_extractor = AudioFeatureExtractor(self.config.feature_config)
        self.sound_matcher = SoundMatcher(
            self.feature_extractor, 
            self.config.matching_config
        )
        self.template_database = TemplateDatabase(self.feature_extractor)
        self.detection_filter = DetectionFilter(self.config.filter_config)
        
        # Detection state
        self.consecutive_detections: Dict[str, int] = {}
        self.detection_callbacks: List[Callable[[AudioDetection], None]] = []
        self.is_processing = False
        
        logger.info(f"SoundRecognitionEngine initialized with config: {self.config}")
    
    def initialize_templates(self) -> bool:
        """
        Initialize the recognition engine with default templates.
        
        Returns:
            True if templates loaded successfully, False otherwise
        """
        try:
            # Load default CS2 templates
            if not self.template_database.load_default_templates():
                logger.error("Failed to load default templates")
                return False
            
            # Add templates to matcher
            templates_added = 0
            for template_name in self.template_database.list_templates():
                template = self.template_database.get_template(template_name)
                if template and self.sound_matcher.add_template(template):
                    templates_added += 1
            
            logger.info(f"Initialized with {templates_added} templates")
            return templates_added > 0
            
        except Exception as e:
            logger.error(f"Error initializing templates: {e}")
            return False
    
    def add_custom_template(self, name: str, audio_data: np.ndarray, 
                           sample_rate: int, file_path: Optional[str] = None) -> bool:
        """
        Add a custom sound template to the recognition engine.
        
        Args:
            name: Name for the template
            audio_data: Raw audio data
            sample_rate: Sample rate of audio data
            file_path: Optional path to source audio file
            
        Returns:
            True if template added successfully, False otherwise
        """
        try:
            # Add to template database
            if not self.template_database.add_custom_template(name, audio_data, sample_rate, file_path):
                return False
            
            # Add to sound matcher
            template = self.template_database.get_template(name)
            if template and self.sound_matcher.add_template(template):
                logger.info(f"Added custom template '{name}' to recognition engine")
                return True
            else:
                # Remove from database if matcher failed
                self.template_database.remove_template(name)
                return False
                
        except Exception as e:
            logger.error(f"Error adding custom template '{name}': {e}")
            return False
    
    def remove_template(self, name: str) -> bool:
        """
        Remove a template from the recognition engine.
        
        Args:
            name: Name of template to remove
            
        Returns:
            True if template removed successfully, False otherwise
        """
        try:
            # Remove from sound matcher
            matcher_removed = self.sound_matcher.remove_template(name)
            
            # Remove from template database
            db_removed = self.template_database.remove_template(name)
            
            if matcher_removed or db_removed:
                logger.info(f"Removed template '{name}' from recognition engine")
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Error removing template '{name}': {e}")
            return False
    
    def process_audio_chunk(self, audio_data: np.ndarray, 
                           sample_rate: Optional[int] = None) -> List[AudioDetection]:
        """
        Process a single audio chunk for sound detection.
        
        Args:
            audio_data: Audio chunk to process
            sample_rate: Sample rate of audio data
            
        Returns:
            List of filtered detections that should trigger actions
        """
        if self.is_processing:
            logger.warning("Already processing audio chunk, skipping")
            return []
        
        self.is_processing = True
        detections = []
        
        try:
            import time
            start_time = time.time()
            
            # Detect sounds using matcher
            raw_detection = self.sound_matcher.detect_sound(audio_data, sample_rate)
            
            if raw_detection:
                # Apply consecutive detection requirement
                if self._check_consecutive_detection(raw_detection):
                    # Apply detection filtering
                    if self.detection_filter.should_trigger_action(raw_detection):
                        raw_detection.triggered_action = True
                        detections.append(raw_detection)
                        
                        # Notify callbacks
                        self._notify_detection_callbacks(raw_detection)
                        
                        logger.info(f"Processed detection: '{raw_detection.sound_name}' "
                                   f"confidence={raw_detection.confidence:.3f}")
                    else:
                        # Detection was filtered out
                        raw_detection.triggered_action = False
                        logger.debug(f"Detection filtered: '{raw_detection.sound_name}'")
                else:
                    logger.debug(f"Consecutive detection requirement not met: '{raw_detection.sound_name}'")
            
            # Check processing time
            processing_time = (time.time() - start_time) * 1000
            if processing_time > self.config.max_processing_time_ms:
                logger.warning(f"Audio processing took {processing_time:.1f}ms "
                              f"(limit: {self.config.max_processing_time_ms}ms)")
            
            return detections
            
        except Exception as e:
            logger.error(f"Error processing audio chunk: {e}")
            return []
        finally:
            self.is_processing = False
    
    async def process_audio_chunk_async(self, audio_data: np.ndarray, 
                                       sample_rate: Optional[int] = None) -> List[AudioDetection]:
        """
        Asynchronously process audio chunk for sound detection.
        
        Args:
            audio_data: Audio chunk to process
            sample_rate: Sample rate of audio data
            
        Returns:
            List of filtered detections that should trigger actions
        """
        # Run processing in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, 
            self.process_audio_chunk, 
            audio_data, 
            sample_rate
        )
    
    def process_audio_stream(self, audio_chunks: List[np.ndarray], 
                            sample_rate: Optional[int] = None) -> List[AudioDetection]:
        """
        Process multiple audio chunks as a stream.
        
        Args:
            audio_chunks: List of audio chunks to process
            sample_rate: Sample rate of audio data
            
        Returns:
            List of all filtered detections from the stream
        """
        all_detections = []
        
        for i, chunk in enumerate(audio_chunks):
            try:
                chunk_detections = self.process_audio_chunk(chunk, sample_rate)
                all_detections.extend(chunk_detections)
                
                logger.debug(f"Processed chunk {i+1}/{len(audio_chunks)}, "
                           f"found {len(chunk_detections)} detections")
                
            except Exception as e:
                logger.error(f"Error processing chunk {i+1}: {e}")
                continue
        
        logger.info(f"Processed {len(audio_chunks)} chunks, "
                   f"total detections: {len(all_detections)}")
        
        return all_detections
    
    def _check_consecutive_detection(self, detection: AudioDetection) -> bool:
        """
        Check if consecutive detection requirement is met.
        
        Args:
            detection: AudioDetection to check
            
        Returns:
            True if consecutive requirement is met, False otherwise
        """
        sound_name = detection.sound_name
        
        # Increment consecutive count
        self.consecutive_detections[sound_name] = self.consecutive_detections.get(sound_name, 0) + 1
        
        # Reset counts for other sounds (they weren't detected this time)
        for other_sound in list(self.consecutive_detections.keys()):
            if other_sound != sound_name:
                self.consecutive_detections[other_sound] = 0
        
        # Check if requirement is met
        consecutive_count = self.consecutive_detections[sound_name]
        required_count = self.config.require_consecutive_detections
        
        if consecutive_count >= required_count:
            logger.debug(f"Consecutive detection requirement met for '{sound_name}': "
                        f"{consecutive_count}/{required_count}")
            return True
        else:
            logger.debug(f"Consecutive detection requirement not met for '{sound_name}': "
                        f"{consecutive_count}/{required_count}")
            return False
    
    def _notify_detection_callbacks(self, detection: AudioDetection) -> None:
        """
        Notify all registered detection callbacks.
        
        Args:
            detection: AudioDetection to notify about
        """
        for callback in self.detection_callbacks:
            try:
                callback(detection)
            except Exception as e:
                logger.error(f"Error in detection callback: {e}")
    
    def register_detection_callback(self, callback: Callable[[AudioDetection], None]) -> None:
        """
        Register a callback to be called when detections occur.
        
        Args:
            callback: Function to call with AudioDetection
        """
        self.detection_callbacks.append(callback)
        logger.debug(f"Registered detection callback: {callback.__name__}")
    
    def unregister_detection_callback(self, callback: Callable[[AudioDetection], None]) -> bool:
        """
        Unregister a detection callback.
        
        Args:
            callback: Function to remove from callbacks
            
        Returns:
            True if callback was removed, False if not found
        """
        try:
            self.detection_callbacks.remove(callback)
            logger.debug(f"Unregistered detection callback: {callback.__name__}")
            return True
        except ValueError:
            logger.warning(f"Callback not found for removal: {callback.__name__}")
            return False
    
    def get_template_list(self) -> List[str]:
        """
        Get list of all loaded template names.
        
        Returns:
            List of template names
        """
        return self.template_database.list_templates()
    
    def get_recognition_stats(self) -> Dict[str, Any]:
        """
        Get comprehensive statistics about the recognition engine.
        
        Returns:
            Dictionary containing recognition statistics
        """
        return {
            'templates': {
                'total_count': self.template_database.get_template_count(),
                'default_templates': len(self.template_database.list_default_templates()),
                'custom_templates': len(self.template_database.list_custom_templates()),
                'template_names': self.template_database.list_templates()
            },
            'matching': self.sound_matcher.get_matching_stats(),
            'filtering': self.detection_filter.get_detection_stats(),
            'consecutive_detections': dict(self.consecutive_detections),
            'callbacks_registered': len(self.detection_callbacks),
            'is_processing': self.is_processing
        }

    def recognize(self, audio_data: np.ndarray, sample_rate: Optional[int] = None) -> Optional[AudioDetection]:
        """Convenience method to process a single audio buffer and return first detection.

        This wraps process_audio_chunk for legacy callers/tests expecting a single
        detection object (or None) instead of a list.

        Args:
            audio_data: Raw audio data buffer.
            sample_rate: Optional sample rate.

        Returns:
            First AudioDetection if any detection triggered, else None.
        """
        detections = self.process_audio_chunk(audio_data, sample_rate)
        return detections[0] if detections else None
    
    def update_confidence_threshold(self, threshold: float) -> bool:
        """
        Update confidence threshold for both matching and filtering.
        
        Args:
            threshold: New confidence threshold (0.0 to 1.0)
            
        Returns:
            True if updated successfully, False otherwise
        """
        if not 0.0 <= threshold <= 1.0:
            logger.error(f"Invalid confidence threshold: {threshold}")
            return False
        
        try:
            # Update matcher threshold
            self.sound_matcher.config.confidence_threshold = threshold
            
            # Update filter threshold
            self.detection_filter.config.min_confidence_threshold = threshold
            
            logger.info(f"Updated confidence threshold to {threshold}")
            return True
            
        except Exception as e:
            logger.error(f"Error updating confidence threshold: {e}")
            return False
    
    def reset_detection_state(self) -> None:
        """Reset all detection state and history."""
        self.consecutive_detections.clear()
        self.detection_filter.reset_history()
        logger.info("Reset detection state and history")
    
    def save_custom_templates(self) -> int:
        """
        Save all custom templates to disk.
        
        Returns:
            Number of templates saved successfully
        """
        return self.template_database.save_all_custom_templates()
    
    def load_custom_templates(self) -> int:
        """
        Load custom templates from disk and add to matcher.
        
        Returns:
            Number of templates loaded successfully
        """
        try:
            # Load from database
            loaded_count = self.template_database.load_all_custom_templates()
            
            # Add loaded templates to matcher
            added_count = 0
            for template_name in self.template_database.list_custom_templates():
                template = self.template_database.get_template(template_name)
                if template and self.sound_matcher.add_template(template):
                    added_count += 1
            
            logger.info(f"Loaded {loaded_count} custom templates from disk, "
                       f"added {added_count} to matcher")
            return added_count
            
        except Exception as e:
            logger.error(f"Error loading custom templates: {e}")
            return 0
    
    def validate_configuration(self) -> Dict[str, List[str]]:
        """
        Validate all component configurations.
        
        Returns:
            Dictionary mapping component names to validation error lists
        """
        validation_results = {}
        
        # Validate main config
        if not self.config.validate():
            validation_results['recognition_config'] = ["Invalid recognition configuration"]
        
        # Validate feature extractor config
        if not self.feature_extractor.config.validate():
            validation_results['feature_config'] = ["Invalid feature extraction configuration"]
        
        # Validate matching config
        if not self.sound_matcher.config.validate():
            validation_results['matching_config'] = ["Invalid matching configuration"]
        
        # Validate filter config
        if not self.detection_filter.config.validate():
            validation_results['filter_config'] = ["Invalid filter configuration"]
        
        # Validate templates
        template_errors = self.template_database.validate_all_templates()
        if template_errors:
            validation_results['templates'] = template_errors
        
        return validation_results
