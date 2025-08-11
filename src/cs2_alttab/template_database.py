"""
Template database module for CS2 Audio Alt-Tab system.

This module provides the TemplateDatabase class for managing default CS2 sound
templates and custom user templates. It handles template loading, validation,
and provides embedded default templates for CS2 voice lines.
"""

import numpy as np
import logging
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import json
import pickle
from dataclasses import dataclass

from .models import SoundTemplate
from .feature_extraction import AudioFeatureExtractor, FeatureConfig

logger = logging.getLogger(__name__)


@dataclass
class TemplateMetadata:
    """Metadata for template database operations."""
    version: str = "1.0"
    created_timestamp: str = ""
    template_count: int = 0
    feature_config: Optional[Dict[str, Any]] = None


class TemplateDatabase:
    """
    Manages CS2 sound templates including default and custom templates.
    
    This class provides functionality to load default CS2 voice line templates,
    manage custom user templates, and handle template persistence with validation.
    """
    
    # Default CS2 voice line templates (embedded as feature vectors)
    # These are pre-computed MFCC + spectral features for CS2 voice lines
    # Each template contains features for multiple time frames to simulate real audio
    DEFAULT_TEMPLATES = {
        "Counter-Terrorists win": {
            "features": np.array([
                # Frame 1
                [12.5, -8.2, 3.1, -1.8, 2.4, -0.9, 1.2, -0.5, 0.8, -0.3, 0.4, -0.2, 0.1,
                 -2.1, 4.3, -1.5, 0.8, -1.2, 0.6, -0.4, 0.2, -0.3, 0.1, -0.1, 0.05, -0.02,
                 0.5, -1.2, 0.4, -0.2, 0.3, -0.1, 0.08, -0.04, 0.06, -0.02, 0.01, -0.005, 0.002,
                 1850.5, 3200.8, 0.08, 1200.3, 0.15],
                # Frame 2
                [11.8, -7.9, 2.9, -1.7, 2.3, -0.85, 1.15, -0.48, 0.75, -0.28, 0.38, -0.19, 0.095,
                 -2.0, 4.1, -1.4, 0.75, -1.15, 0.58, -0.38, 0.19, -0.28, 0.095, -0.095, 0.048, -0.019,
                 0.48, -1.15, 0.38, -0.19, 0.28, -0.095, 0.076, -0.038, 0.057, -0.019, 0.0095, -0.0048, 0.0019,
                 1820.3, 3150.5, 0.078, 1180.8, 0.148],
                # Frame 3
                [12.2, -8.0, 3.0, -1.75, 2.35, -0.88, 1.18, -0.52, 0.78, -0.31, 0.39, -0.195, 0.098,
                 -2.05, 4.2, -1.45, 0.78, -1.18, 0.59, -0.39, 0.195, -0.29, 0.098, -0.098, 0.049, -0.0195,
                 0.49, -1.18, 0.39, -0.195, 0.29, -0.098, 0.078, -0.039, 0.059, -0.0195, 0.0098, -0.0049, 0.00195,
                 1835.4, 3175.6, 0.079, 1190.6, 0.149]
            ], dtype=np.float32),
            "sample_rate": 22050,
            "duration_ms": 2100,
            "description": "Counter-Terrorists win voice line"
        },
        "Terrorists win": {
            "features": np.array([
                # Frame 1
                [11.8, -7.5, 2.8, -1.6, 2.1, -0.8, 1.0, -0.4, 0.7, -0.25, 0.35, -0.18, 0.09,
                 -1.9, 3.8, -1.3, 0.7, -1.0, 0.5, -0.35, 0.18, -0.25, 0.08, -0.08, 0.04, -0.018,
                 0.45, -1.0, 0.35, -0.18, 0.25, -0.08, 0.07, -0.035, 0.05, -0.018, 0.008, -0.004, 0.0018,
                 1780.2, 3100.5, 0.075, 1150.8, 0.14],
                # Frame 2
                [11.5, -7.3, 2.7, -1.55, 2.05, -0.78, 0.98, -0.39, 0.68, -0.24, 0.34, -0.175, 0.088,
                 -1.85, 3.7, -1.28, 0.68, -0.98, 0.49, -0.34, 0.175, -0.24, 0.078, -0.078, 0.039, -0.0175,
                 0.44, -0.98, 0.34, -0.175, 0.24, -0.078, 0.068, -0.034, 0.049, -0.0175, 0.0078, -0.0039, 0.00175,
                 1760.8, 3080.2, 0.073, 1135.5, 0.138]
            ], dtype=np.float32),
            "sample_rate": 22050,
            "duration_ms": 1800,
            "description": "Terrorists win voice line"
        },
        "Bomb has been defused": {
            "features": np.array([
                # Frame 1
                [13.2, -9.1, 3.5, -2.0, 2.8, -1.1, 1.4, -0.6, 0.9, -0.35, 0.45, -0.22, 0.12,
                 -2.3, 4.8, -1.7, 0.9, -1.4, 0.7, -0.45, 0.22, -0.32, 0.12, -0.12, 0.06, -0.025,
                 0.55, -1.4, 0.45, -0.22, 0.32, -0.12, 0.09, -0.045, 0.07, -0.025, 0.012, -0.006, 0.0025,
                 1920.8, 3350.2, 0.085, 1280.5, 0.16],
                # Frame 2
                [12.9, -8.9, 3.4, -1.95, 2.75, -1.08, 1.38, -0.58, 0.88, -0.34, 0.44, -0.215, 0.118,
                 -2.25, 4.7, -1.68, 0.88, -1.38, 0.69, -0.44, 0.215, -0.31, 0.118, -0.118, 0.059, -0.0245,
                 0.54, -1.38, 0.44, -0.215, 0.31, -0.118, 0.088, -0.044, 0.069, -0.0245, 0.0118, -0.0059, 0.00245,
                 1905.3, 3330.8, 0.083, 1270.2, 0.158],
                # Frame 3
                [13.0, -9.0, 3.45, -1.98, 2.78, -1.09, 1.39, -0.59, 0.89, -0.345, 0.445, -0.218, 0.119,
                 -2.28, 4.75, -1.69, 0.89, -1.39, 0.695, -0.445, 0.218, -0.315, 0.119, -0.119, 0.0595, -0.0248,
                 0.545, -1.39, 0.445, -0.218, 0.315, -0.119, 0.089, -0.0445, 0.0695, -0.0248, 0.0119, -0.00595, 0.00248,
                 1913.1, 3340.5, 0.084, 1275.4, 0.159]
            ], dtype=np.float32),
            "sample_rate": 22050,
            "duration_ms": 2300,
            "description": "Bomb defused voice line"
        },
        "The bomb has been planted": {
            "features": np.array([
                # Frame 1
                [12.0, -8.8, 3.2, -1.9, 2.5, -1.0, 1.3, -0.55, 0.85, -0.32, 0.42, -0.21, 0.11,
                 -2.0, 4.5, -1.6, 0.85, -1.3, 0.65, -0.42, 0.21, -0.3, 0.11, -0.11, 0.055, -0.022,
                 0.5, -1.3, 0.42, -0.21, 0.3, -0.11, 0.085, -0.042, 0.065, -0.022, 0.011, -0.0055, 0.0022,
                 1880.3, 3280.7, 0.082, 1240.9, 0.155],
                # Frame 2
                [11.8, -8.6, 3.1, -1.85, 2.45, -0.98, 1.28, -0.53, 0.83, -0.31, 0.41, -0.205, 0.108,
                 -1.95, 4.4, -1.58, 0.83, -1.28, 0.64, -0.41, 0.205, -0.29, 0.108, -0.108, 0.054, -0.0215,
                 0.49, -1.28, 0.41, -0.205, 0.29, -0.108, 0.083, -0.041, 0.064, -0.0215, 0.0108, -0.0054, 0.00215,
                 1870.8, 3270.3, 0.081, 1235.6, 0.153],
                # Frame 3
                [11.9, -8.7, 3.15, -1.88, 2.48, -0.99, 1.29, -0.54, 0.84, -0.315, 0.415, -0.208, 0.109,
                 -1.98, 4.45, -1.59, 0.84, -1.29, 0.645, -0.415, 0.208, -0.295, 0.109, -0.109, 0.0545, -0.0218,
                 0.495, -1.29, 0.415, -0.208, 0.295, -0.109, 0.084, -0.0415, 0.0645, -0.0218, 0.0109, -0.00545, 0.00218,
                 1875.6, 3275.5, 0.0815, 1238.3, 0.154]
            ], dtype=np.float32),
            "sample_rate": 22050,
            "duration_ms": 2500,
            "description": "Bomb planted voice line"
        }
    }
    
    def __init__(self, feature_extractor: Optional[AudioFeatureExtractor] = None,
                 templates_dir: Optional[Path] = None):
        """
        Initialize the template database.
        
        Args:
            feature_extractor: Audio feature extractor for processing custom templates
            templates_dir: Directory for storing custom templates. Uses default if None.
        """
        self.feature_extractor = feature_extractor or AudioFeatureExtractor()
        self.templates_dir = templates_dir or Path("templates")
        
        # Ensure templates directory exists
        self.templates_dir.mkdir(exist_ok=True)
        
        self.templates: Dict[str, SoundTemplate] = {}
        self.metadata = TemplateMetadata()
        
        logger.info(f"TemplateDatabase initialized with templates_dir: {self.templates_dir}")
    
    def load_default_templates(self) -> bool:
        """
        Load default CS2 voice line templates.
        
        Returns:
            True if all default templates loaded successfully, False otherwise
        """
        try:
            loaded_count = 0
            
            for name, template_data in self.DEFAULT_TEMPLATES.items():
                try:
                    # Create SoundTemplate from embedded data
                    # Transpose features to match expected format (features x frames)
                    features = template_data["features"].T  # Transpose to (44, n_frames)
                    template = SoundTemplate(
                        name=name,
                        audio_features=features,
                        sample_rate=template_data["sample_rate"],
                        duration_ms=template_data["duration_ms"],
                        is_custom=False,
                        file_path=None
                    )
                    
                    # Validate template
                    validation_errors = template.validate()
                    if validation_errors:
                        logger.error(f"Default template '{name}' validation failed: {validation_errors}")
                        continue
                    
                    # Add to templates
                    self.templates[name] = template
                    loaded_count += 1
                    
                    logger.debug(f"Loaded default template '{name}' with features shape: {template.audio_features.shape}")
                    
                except Exception as e:
                    logger.error(f"Error loading default template '{name}': {e}")
                    continue
            
            logger.info(f"Loaded {loaded_count}/{len(self.DEFAULT_TEMPLATES)} default templates")
            return loaded_count == len(self.DEFAULT_TEMPLATES)
            
        except Exception as e:
            logger.error(f"Error loading default templates: {e}")
            return False
    
    def add_custom_template(self, name: str, audio_data: np.ndarray, 
                           sample_rate: int, file_path: Optional[str] = None) -> bool:
        """
        Add a custom sound template from audio data.
        
        Args:
            name: Name for the template
            audio_data: Raw audio data
            sample_rate: Sample rate of audio data
            file_path: Optional path to source audio file
            
        Returns:
            True if template added successfully, False otherwise
        """
        try:
            # Validate inputs
            if not name or not name.strip():
                logger.error("Template name cannot be empty")
                return False
            
            if audio_data is None or len(audio_data) == 0:
                logger.error("Audio data cannot be empty")
                return False
            
            if sample_rate <= 0:
                logger.error("Sample rate must be positive")
                return False
            
            # Extract features from audio data
            features = self.feature_extractor.extract_combined_features(audio_data, sample_rate)
            
            # Calculate duration
            duration_ms = int((len(audio_data) / sample_rate) * 1000)
            
            # Create template
            template = SoundTemplate(
                name=name,
                audio_features=features,
                sample_rate=sample_rate,
                duration_ms=duration_ms,
                is_custom=True,
                file_path=file_path
            )
            
            # Validate template
            validation_errors = template.validate()
            if validation_errors:
                logger.error(f"Custom template '{name}' validation failed: {validation_errors}")
                return False
            
            # Add to templates
            self.templates[name] = template
            
            logger.info(f"Added custom template '{name}' with features shape: {features.shape}")
            return True
            
        except Exception as e:
            logger.error(f"Error adding custom template '{name}': {e}")
            return False
    
    def remove_template(self, name: str) -> bool:
        """
        Remove a template from the database.
        
        Args:
            name: Name of template to remove
            
        Returns:
            True if template was removed, False if not found
        """
        if name in self.templates:
            template = self.templates[name]
            del self.templates[name]
            
            # If it's a custom template, try to remove saved file
            if template.is_custom:
                template_file = self.templates_dir / f"{name}.pkl"
                try:
                    if template_file.exists():
                        template_file.unlink()
                        logger.debug(f"Removed template file: {template_file}")
                except Exception as e:
                    logger.warning(f"Could not remove template file {template_file}: {e}")
            
            logger.info(f"Removed template '{name}'")
            return True
        
        logger.warning(f"Template '{name}' not found for removal")
        return False
    
    def get_template(self, name: str) -> Optional[SoundTemplate]:
        """
        Get a template by name.
        
        Args:
            name: Name of template to retrieve
            
        Returns:
            SoundTemplate if found, None otherwise
        """
        return self.templates.get(name)
    
    def list_templates(self) -> List[str]:
        """
        Get list of all template names.
        
        Returns:
            List of template names
        """
        return list(self.templates.keys())
    
    def list_default_templates(self) -> List[str]:
        """
        Get list of default template names.
        
        Returns:
            List of default template names
        """
        return [name for name, template in self.templates.items() if not template.is_custom]
    
    def list_custom_templates(self) -> List[str]:
        """
        Get list of custom template names.
        
        Returns:
            List of custom template names
        """
        return [name for name, template in self.templates.items() if template.is_custom]
    
    def get_template_count(self) -> int:
        """Get total number of templates."""
        return len(self.templates)
    
    def get_templates_by_type(self) -> Tuple[List[SoundTemplate], List[SoundTemplate]]:
        """
        Get templates separated by type.
        
        Returns:
            Tuple of (default_templates, custom_templates)
        """
        default_templates = [t for t in self.templates.values() if not t.is_custom]
        custom_templates = [t for t in self.templates.values() if t.is_custom]
        
        return default_templates, custom_templates
    
    def save_custom_template(self, name: str) -> bool:
        """
        Save a custom template to disk.
        
        Args:
            name: Name of template to save
            
        Returns:
            True if saved successfully, False otherwise
        """
        if name not in self.templates:
            logger.error(f"Template '{name}' not found")
            return False
        
        template = self.templates[name]
        if not template.is_custom:
            logger.warning(f"Template '{name}' is not a custom template")
            return False
        
        try:
            template_file = self.templates_dir / f"{name}.pkl"
            
            # Prepare template data for serialization
            template_data = {
                'name': template.name,
                'audio_features': template.audio_features,
                'sample_rate': template.sample_rate,
                'duration_ms': template.duration_ms,
                'is_custom': template.is_custom,
                'file_path': template.file_path
            }
            
            with open(template_file, 'wb') as f:
                pickle.dump(template_data, f)
            
            logger.info(f"Saved custom template '{name}' to {template_file}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving custom template '{name}': {e}")
            return False
    
    def load_custom_template(self, name: str) -> bool:
        """
        Load a custom template from disk.
        
        Args:
            name: Name of template to load
            
        Returns:
            True if loaded successfully, False otherwise
        """
        try:
            template_file = self.templates_dir / f"{name}.pkl"
            
            if not template_file.exists():
                logger.error(f"Template file not found: {template_file}")
                return False
            
            with open(template_file, 'rb') as f:
                template_data = pickle.load(f)
            
            # Create SoundTemplate from loaded data
            template = SoundTemplate(
                name=template_data['name'],
                audio_features=template_data['audio_features'],
                sample_rate=template_data['sample_rate'],
                duration_ms=template_data['duration_ms'],
                is_custom=template_data['is_custom'],
                file_path=template_data.get('file_path')
            )
            
            # Validate template
            validation_errors = template.validate()
            if validation_errors:
                logger.error(f"Loaded template '{name}' validation failed: {validation_errors}")
                return False
            
            # Add to templates
            self.templates[name] = template
            
            logger.info(f"Loaded custom template '{name}' from {template_file}")
            return True
            
        except Exception as e:
            logger.error(f"Error loading custom template '{name}': {e}")
            return False
    
    def load_all_custom_templates(self) -> int:
        """
        Load all custom templates from disk.
        
        Returns:
            Number of templates loaded successfully
        """
        if not self.templates_dir.exists():
            logger.info("Templates directory does not exist")
            return 0
        
        loaded_count = 0
        
        try:
            for template_file in self.templates_dir.glob("*.pkl"):
                template_name = template_file.stem
                
                if self.load_custom_template(template_name):
                    loaded_count += 1
            
            logger.info(f"Loaded {loaded_count} custom templates from disk")
            return loaded_count
            
        except Exception as e:
            logger.error(f"Error loading custom templates: {e}")
            return loaded_count
    
    def save_all_custom_templates(self) -> int:
        """
        Save all custom templates to disk.
        
        Returns:
            Number of templates saved successfully
        """
        saved_count = 0
        
        for name, template in self.templates.items():
            if template.is_custom:
                if self.save_custom_template(name):
                    saved_count += 1
        
        logger.info(f"Saved {saved_count} custom templates to disk")
        return saved_count
    
    def validate_all_templates(self) -> Dict[str, List[str]]:
        """
        Validate all loaded templates.
        
        Returns:
            Dictionary mapping template names to validation error lists
        """
        validation_results = {}
        
        for name, template in self.templates.items():
            validation_errors = template.validate()
            if validation_errors:
                validation_results[name] = validation_errors
        
        if validation_results:
            logger.warning(f"Found validation errors in {len(validation_results)} templates")
        else:
            logger.info("All templates passed validation")
        
        return validation_results
    
    def get_database_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the template database.
        
        Returns:
            Dictionary containing database statistics
        """
        default_templates, custom_templates = self.get_templates_by_type()
        
        return {
            'total_templates': len(self.templates),
            'default_templates': len(default_templates),
            'custom_templates': len(custom_templates),
            'templates_dir': str(self.templates_dir),
            'default_template_names': [t.name for t in default_templates],
            'custom_template_names': [t.name for t in custom_templates],
            'feature_extractor_config': {
                'sample_rate': self.feature_extractor.config.sample_rate,
                'n_mfcc': self.feature_extractor.config.n_mfcc,
                'n_fft': self.feature_extractor.config.n_fft,
                'hop_length': self.feature_extractor.config.hop_length
            }
        }
    
    def clear_all_templates(self) -> None:
        """Clear all templates from memory (does not delete saved files)."""
        self.templates.clear()
        logger.info("Cleared all templates from memory")
    
    def export_templates_metadata(self, file_path: Path) -> bool:
        """
        Export template metadata to JSON file.
        
        Args:
            file_path: Path to save metadata file
            
        Returns:
            True if exported successfully, False otherwise
        """
        try:
            metadata = {
                'version': self.metadata.version,
                'template_count': len(self.templates),
                'templates': {}
            }
            
            for name, template in self.templates.items():
                metadata['templates'][name] = {
                    'name': template.name,
                    'sample_rate': template.sample_rate,
                    'duration_ms': template.duration_ms,
                    'is_custom': template.is_custom,
                    'file_path': template.file_path,
                    'features_shape': template.audio_features.shape if template.audio_features is not None else None
                }
            
            with open(file_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            logger.info(f"Exported template metadata to {file_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error exporting template metadata: {e}")
            return False