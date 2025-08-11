"""
Settings management for the CS2 Audio Alt-Tab system.

This module provides functionality for loading, saving, validating, and managing
application configuration settings with support for profiles and import/export.
"""

import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime
import logging

from .models import AppConfig

logger = logging.getLogger(__name__)


class SettingsManager:
    """
    Manages application configuration settings with persistence and validation.
    
    Provides functionality for loading/saving settings, profile management,
    and configuration import/export for sharing user profiles.
    """
    
    def __init__(self, config_dir: Optional[Path] = None):
        """
        Initialize settings manager.
        
        Args:
            config_dir: Directory for storing configuration files.
                       Defaults to ~/.cs2_alttab/
        """
        if config_dir is None:
            config_dir = Path.home() / ".cs2_alttab"
        
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(parents=True, exist_ok=True)
        
        self.config_file = self.config_dir / "config.json"
        self.profiles_dir = self.config_dir / "profiles"
        self.profiles_dir.mkdir(exist_ok=True)
        
        self._current_config: Optional[AppConfig] = None
        self._config_loaded = False
    
    def load_config(self) -> AppConfig:
        """
        Load configuration from file or create default if not exists.
        
        Returns:
            Loaded or default AppConfig instance.
            
        Raises:
            ValueError: If configuration validation fails.
        """
        try:
            if self.config_file.exists():
                logger.info(f"Loading configuration from {self.config_file}")
                config = AppConfig.load_from_file(self.config_file)
                
                # Validate loaded configuration
                validation_errors = config.validate()
                if validation_errors:
                    logger.warning(f"Configuration validation errors: {validation_errors}")
                    # Use default config but log the issues
                    config = AppConfig()
                    logger.info("Using default configuration due to validation errors")
            else:
                logger.info("No configuration file found, creating default")
                config = AppConfig()
                self.save_config(config)
            
            self._current_config = config
            self._config_loaded = True
            return config
            
        except Exception as e:
            logger.error(f"Failed to load configuration: {e}")
            logger.info("Using default configuration")
            config = AppConfig()
            self._current_config = config
            self._config_loaded = True
            return config
    
    def save_config(self, config: AppConfig) -> bool:
        """
        Save configuration to file with validation.
        
        Args:
            config: Configuration to save.
            
        Returns:
            True if saved successfully, False otherwise.
        """
        try:
            # Validate configuration before saving
            validation_errors = config.validate()
            if validation_errors:
                logger.error(f"Cannot save invalid configuration: {validation_errors}")
                return False
            
            # Create backup of existing config
            if self.config_file.exists():
                backup_file = self.config_file.with_suffix('.json.backup')
                shutil.copy2(self.config_file, backup_file)
                logger.debug(f"Created backup at {backup_file}")
            
            # Save new configuration
            config.save_to_file(self.config_file)
            self._current_config = config
            logger.info(f"Configuration saved to {self.config_file}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save configuration: {e}")
            return False
    
    def get_current_config(self) -> AppConfig:
        """
        Get current configuration, loading if necessary.
        
        Returns:
            Current AppConfig instance.
        """
        if not self._config_loaded or self._current_config is None:
            return self.load_config()
        return self._current_config
    
    def update_config(self, **kwargs) -> bool:
        """
        Update specific configuration values and save.
        
        Args:
            **kwargs: Configuration values to update.
            
        Returns:
            True if updated successfully, False otherwise.
        """
        try:
            current = self.get_current_config()
            
            # Create new config with updated values
            config_dict = current.to_dict()
            config_dict.update(kwargs)
            
            new_config = AppConfig.from_dict(config_dict)
            return self.save_config(new_config)
            
        except Exception as e:
            logger.error(f"Failed to update configuration: {e}")
            return False
    
    def reset_to_defaults(self) -> bool:
        """
        Reset configuration to default values.
        
        Returns:
            True if reset successfully, False otherwise.
        """
        try:
            default_config = AppConfig()
            return self.save_config(default_config)
        except Exception as e:
            logger.error(f"Failed to reset configuration: {e}")
            return False
    
    def list_profiles(self) -> List[str]:
        """
        List available configuration profiles.
        
        Returns:
            List of profile names.
        """
        try:
            profiles = []
            for profile_file in self.profiles_dir.glob("*.json"):
                profiles.append(profile_file.stem)
            return sorted(profiles)
        except Exception as e:
            logger.error(f"Failed to list profiles: {e}")
            return []
    
    def save_profile(self, profile_name: str, config: Optional[AppConfig] = None) -> bool:
        """
        Save current or specified configuration as a named profile.
        
        Args:
            profile_name: Name for the profile.
            config: Configuration to save. Uses current config if None.
            
        Returns:
            True if saved successfully, False otherwise.
        """
        try:
            if config is None:
                config = self.get_current_config()
            
            # Validate profile name
            if not profile_name or not profile_name.strip():
                logger.error("Profile name cannot be empty")
                return False
            
            # Sanitize profile name for filesystem
            safe_name = "".join(c for c in profile_name if c.isalnum() or c in (' ', '-', '_')).strip()
            if not safe_name:
                logger.error("Profile name contains no valid characters")
                return False
            
            profile_file = self.profiles_dir / f"{safe_name}.json"
            
            # Add metadata to profile
            profile_data = config.to_dict()
            profile_data['_profile_metadata'] = {
                'name': profile_name,
                'created_at': datetime.now().isoformat(),
                'version': '1.0'
            }
            
            with open(profile_file, 'w') as f:
                json.dump(profile_data, f, indent=2)
            
            logger.info(f"Profile '{profile_name}' saved to {profile_file}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save profile '{profile_name}': {e}")
            return False
    
    def load_profile(self, profile_name: str) -> Optional[AppConfig]:
        """
        Load configuration from a named profile.
        
        Args:
            profile_name: Name of the profile to load.
            
        Returns:
            Loaded AppConfig or None if failed.
        """
        try:
            # Try exact match first
            profile_file = self.profiles_dir / f"{profile_name}.json"
            
            if not profile_file.exists():
                logger.error(f"Profile '{profile_name}' not found")
                return None
            
            with open(profile_file, 'r') as f:
                profile_data = json.load(f)
            
            # Remove metadata before creating config
            profile_data.pop('_profile_metadata', None)
            
            config = AppConfig.from_dict(profile_data)
            
            # Validate loaded profile
            validation_errors = config.validate()
            if validation_errors:
                logger.error(f"Profile '{profile_name}' validation errors: {validation_errors}")
                return None
            
            logger.info(f"Profile '{profile_name}' loaded successfully")
            return config
            
        except Exception as e:
            logger.error(f"Failed to load profile '{profile_name}': {e}")
            return None
    
    def apply_profile(self, profile_name: str) -> bool:
        """
        Load and apply a configuration profile.
        
        Args:
            profile_name: Name of the profile to apply.
            
        Returns:
            True if applied successfully, False otherwise.
        """
        config = self.load_profile(profile_name)
        if config is None:
            return False
        
        return self.save_config(config)
    
    def delete_profile(self, profile_name: str) -> bool:
        """
        Delete a configuration profile.
        
        Args:
            profile_name: Name of the profile to delete.
            
        Returns:
            True if deleted successfully, False otherwise.
        """
        try:
            profile_file = self.profiles_dir / f"{profile_name}.json"
            
            if not profile_file.exists():
                logger.error(f"Profile '{profile_name}' not found")
                return False
            
            profile_file.unlink()
            logger.info(f"Profile '{profile_name}' deleted")
            return True
            
        except Exception as e:
            logger.error(f"Failed to delete profile '{profile_name}': {e}")
            return False
    
    def export_config(self, export_path: Path, include_profiles: bool = False) -> bool:
        """
        Export current configuration to a file for sharing.
        
        Args:
            export_path: Path where to save the exported configuration.
            include_profiles: Whether to include all profiles in export.
            
        Returns:
            True if exported successfully, False otherwise.
        """
        try:
            export_data = {
                'config': self.get_current_config().to_dict(),
                'exported_at': datetime.now().isoformat(),
                'version': '1.0'
            }
            
            if include_profiles:
                profiles = {}
                for profile_name in self.list_profiles():
                    profile_config = self.load_profile(profile_name)
                    if profile_config:
                        profiles[profile_name] = profile_config.to_dict()
                export_data['profiles'] = profiles
            
            with open(export_path, 'w') as f:
                json.dump(export_data, f, indent=2)
            
            logger.info(f"Configuration exported to {export_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to export configuration: {e}")
            return False
    
    def import_config(self, import_path: Path, apply_immediately: bool = True) -> bool:
        """
        Import configuration from an exported file.
        
        Args:
            import_path: Path to the exported configuration file.
            apply_immediately: Whether to apply the imported config immediately.
            
        Returns:
            True if imported successfully, False otherwise.
        """
        try:
            if not import_path.exists():
                logger.error(f"Import file not found: {import_path}")
                return False
            
            with open(import_path, 'r') as f:
                import_data = json.load(f)
            
            # Validate import data structure
            if 'config' not in import_data:
                logger.error("Invalid import file: missing 'config' section")
                return False
            
            # Import main configuration
            config = AppConfig.from_dict(import_data['config'])
            validation_errors = config.validate()
            if validation_errors:
                logger.error(f"Imported configuration validation errors: {validation_errors}")
                return False
            
            if apply_immediately:
                if not self.save_config(config):
                    return False
            
            # Import profiles if present
            if 'profiles' in import_data:
                for profile_name, profile_data in import_data['profiles'].items():
                    try:
                        profile_config = AppConfig.from_dict(profile_data)
                        self.save_profile(profile_name, profile_config)
                    except Exception as e:
                        logger.warning(f"Failed to import profile '{profile_name}': {e}")
            
            logger.info(f"Configuration imported from {import_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to import configuration: {e}")
            return False
    
    def get_config_info(self) -> Dict[str, Any]:
        """
        Get information about current configuration and profiles.
        
        Returns:
            Dictionary with configuration information.
        """
        try:
            config = self.get_current_config()
            validation_errors = config.validate()
            
            return {
                'config_file': str(self.config_file),
                'config_exists': self.config_file.exists(),
                'profiles_dir': str(self.profiles_dir),
                'available_profiles': self.list_profiles(),
                'validation_errors': validation_errors,
                'is_valid': len(validation_errors) == 0,
                'last_modified': datetime.fromtimestamp(
                    self.config_file.stat().st_mtime
                ).isoformat() if self.config_file.exists() else None
            }
        except Exception as e:
            logger.error(f"Failed to get configuration info: {e}")
            return {'error': str(e)}