"""
Core data models for the CS2 Audio Alt-Tab system.

This module contains the primary data structures used throughout the application
for audio detection, configuration management, and sound template storage.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List, Dict, Any
import numpy as np
import json
from pathlib import Path


@dataclass
class AudioDetection:
    """
    Represents a detected audio event with associated metadata.
    
    This model captures information about detected CS2 sounds including
    confidence levels, timing, and whether an alt-tab action was triggered.
    """
    sound_name: str
    confidence: float
    timestamp: datetime = field(default_factory=datetime.utcnow)
    audio_chunk: np.ndarray = field(default_factory=lambda: np.array([]))
    triggered_action: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization (excluding audio_chunk)."""
        return {
            'sound_name': self.sound_name,
            'confidence': self.confidence,
            'timestamp': self.timestamp.isoformat(),
            'triggered_action': self.triggered_action,
            'audio_chunk_shape': self.audio_chunk.shape if self.audio_chunk is not None else None
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any], audio_chunk: Optional[np.ndarray] = None) -> 'AudioDetection':
        """Create AudioDetection from dictionary."""
        return cls(
            sound_name=data['sound_name'],
            confidence=data['confidence'],
            timestamp=datetime.fromisoformat(data['timestamp']),
            audio_chunk=audio_chunk,
            triggered_action=data['triggered_action']
        )


@dataclass
class AppConfig:
    """
    Application configuration settings.
    
    Contains all user-configurable settings for audio monitoring,
    detection thresholds, hotkeys, and system behavior.
    """
    # Audio settings
    audio_device_id: Optional[str] = None
    confidence_threshold: float = 0.8
    throttle_delay_ms: int = 2000
    
    # Sound management
    enabled_sounds: List[str] = field(default_factory=lambda: [
        "Counter-Terrorists win",
        "Terrorists win", 
        "Bomb has been defused",
        "The bomb has been planted"
    ])
    custom_sounds_path: str = "custom_sounds"
    
    # System behavior
    monitoring_enabled: bool = True
    suspend_resume_hotkey: str = "ctrl+shift+f12"
    emergency_stop_hotkey: str = "ctrl+shift+f11"
    preferred_trigger_method: str = "sendinput"
    enable_fallback_methods: bool = True
    
    # Performance settings
    use_feature_indexing: bool = True
    max_template_library_size: int = 100
    
    def validate(self) -> List[str]:
        """
        Validate configuration settings and return list of validation errors.
        
        Returns:
            List of validation error messages, empty if valid.
        """
        errors = []
        
        if not 0.0 <= self.confidence_threshold <= 1.0:
            errors.append("confidence_threshold must be between 0.0 and 1.0")
            
        if self.throttle_delay_ms < 0:
            errors.append("throttle_delay_ms must be non-negative")
            
        if self.max_template_library_size <= 0:
            errors.append("max_template_library_size must be positive")
            
        valid_trigger_methods = ["sendinput", "setforeground", "showwindow", "postmessage"]
        if self.preferred_trigger_method not in valid_trigger_methods:
            errors.append(f"preferred_trigger_method must be one of: {valid_trigger_methods}")
            
        return errors
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary for JSON serialization."""
        return {
            'audio_device_id': self.audio_device_id,
            'confidence_threshold': self.confidence_threshold,
            'throttle_delay_ms': self.throttle_delay_ms,
            'enabled_sounds': self.enabled_sounds,
            'custom_sounds_path': self.custom_sounds_path,
            'monitoring_enabled': self.monitoring_enabled,
            'suspend_resume_hotkey': self.suspend_resume_hotkey,
            'emergency_stop_hotkey': self.emergency_stop_hotkey,
            'preferred_trigger_method': self.preferred_trigger_method,
            'enable_fallback_methods': self.enable_fallback_methods,
            'use_feature_indexing': self.use_feature_indexing,
            'max_template_library_size': self.max_template_library_size
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'AppConfig':
        """Create AppConfig from dictionary."""
        return cls(**data)
    
    def save_to_file(self, file_path: Path) -> None:
        """Save configuration to JSON file."""
        with open(file_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load_from_file(cls, file_path: Path) -> 'AppConfig':
        """Load configuration from JSON file."""
        with open(file_path, 'r') as f:
            data = json.load(f)
        return cls.from_dict(data)


@dataclass
class SoundTemplate:
    """
    Audio template for sound recognition.
    
    Contains preprocessed audio features and metadata for template matching
    against incoming audio chunks.
    """
    name: str
    audio_features: np.ndarray
    sample_rate: int
    duration_ms: int
    is_custom: bool
    file_path: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization (excluding audio_features)."""
        return {
            'name': self.name,
            'sample_rate': self.sample_rate,
            'duration_ms': self.duration_ms,
            'is_custom': self.is_custom,
            'file_path': self.file_path,
            'features_shape': self.audio_features.shape if self.audio_features is not None else None
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any], audio_features: Optional[np.ndarray] = None) -> 'SoundTemplate':
        """Create SoundTemplate from dictionary."""
        return cls(
            name=data['name'],
            audio_features=audio_features,
            sample_rate=data['sample_rate'],
            duration_ms=data['duration_ms'],
            is_custom=data['is_custom'],
            file_path=data.get('file_path')
        )
    
    def validate(self) -> List[str]:
        """
        Validate sound template data and return list of validation errors.
        
        Returns:
            List of validation error messages, empty if valid.
        """
        errors = []
        
        if not self.name or not self.name.strip():
            errors.append("name cannot be empty")
            
        if self.sample_rate <= 0:
            errors.append("sample_rate must be positive")
            
        if self.duration_ms <= 0:
            errors.append("duration_ms must be positive")
            
        if self.audio_features is None:
            errors.append("audio_features cannot be None")
        elif self.audio_features.size == 0:
            errors.append("audio_features cannot be empty")
            
        # Custom templates must have a file_path for persistence
        if self.is_custom and not self.file_path:
            errors.append("custom templates must have a file_path")
            
        return errors
