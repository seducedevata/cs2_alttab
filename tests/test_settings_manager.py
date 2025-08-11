"""
Tests for the SettingsManager class.

Tests configuration loading, saving, validation, profile management,
and import/export functionality.
"""

import pytest
import json
import tempfile
import shutil
from pathlib import Path
from datetime import datetime
from unittest.mock import patch, MagicMock

from src.cs2_alttab.settings_manager import SettingsManager
from src.cs2_alttab.models import AppConfig


class TestSettingsManager:
    """Test cases for SettingsManager functionality."""
    
    @pytest.fixture
    def temp_config_dir(self):
        """Create temporary directory for testing."""
        temp_dir = tempfile.mkdtemp()
        yield Path(temp_dir)
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def settings_manager(self, temp_config_dir):
        """Create SettingsManager instance with temporary directory."""
        return SettingsManager(temp_config_dir)
    
    @pytest.fixture
    def sample_config(self):
        """Create sample configuration for testing."""
        return AppConfig(
            audio_device_id="test_device",
            confidence_threshold=0.9,
            throttle_delay_ms=1500,
            enabled_sounds=["Test sound 1", "Test sound 2"],
            monitoring_enabled=False
        )
    
    def test_init_creates_directories(self, temp_config_dir):
        """Test that initialization creates necessary directories."""
        manager = SettingsManager(temp_config_dir)
        
        assert manager.config_dir.exists()
        assert manager.profiles_dir.exists()
        assert manager.config_file == temp_config_dir / "config.json"
    
    def test_load_config_creates_default_when_missing(self, settings_manager):
        """Test loading config creates default when file doesn't exist."""
        config = settings_manager.load_config()
        
        assert isinstance(config, AppConfig)
        assert config.confidence_threshold == 0.8  # Default value
        assert settings_manager.config_file.exists()
    
    def test_load_config_from_existing_file(self, settings_manager, sample_config):
        """Test loading configuration from existing file."""
        # Save sample config first
        settings_manager.save_config(sample_config)
        
        # Create new manager instance to test loading
        new_manager = SettingsManager(settings_manager.config_dir)
        loaded_config = new_manager.load_config()
        
        assert loaded_config.audio_device_id == "test_device"
        assert loaded_config.confidence_threshold == 0.9
        assert loaded_config.throttle_delay_ms == 1500
        assert loaded_config.monitoring_enabled is False
    
    def test_load_config_handles_invalid_file(self, settings_manager):
        """Test loading config handles corrupted/invalid files gracefully."""
        # Write invalid JSON to config file
        with open(settings_manager.config_file, 'w') as f:
            f.write("invalid json content")
        
        config = settings_manager.load_config()
        
        # Should return default config
        assert isinstance(config, AppConfig)
        assert config.confidence_threshold == 0.8  # Default value
    
    def test_save_config_success(self, settings_manager, sample_config):
        """Test successful configuration saving."""
        result = settings_manager.save_config(sample_config)
        
        assert result is True
        assert settings_manager.config_file.exists()
        
        # Verify saved content
        with open(settings_manager.config_file, 'r') as f:
            saved_data = json.load(f)
        
        assert saved_data['audio_device_id'] == "test_device"
        assert saved_data['confidence_threshold'] == 0.9
    
    def test_save_config_creates_backup(self, settings_manager, sample_config):
        """Test that saving config creates backup of existing file."""
        # Save initial config
        initial_config = AppConfig(audio_device_id="initial")
        settings_manager.save_config(initial_config)
        
        # Save new config
        settings_manager.save_config(sample_config)
        
        # Check backup exists
        backup_file = settings_manager.config_file.with_suffix('.json.backup')
        assert backup_file.exists()
        
        # Verify backup contains initial config
        with open(backup_file, 'r') as f:
            backup_data = json.load(f)
        assert backup_data['audio_device_id'] == "initial"
    
    def test_save_config_rejects_invalid(self, settings_manager):
        """Test that saving rejects invalid configuration."""
        invalid_config = AppConfig(confidence_threshold=1.5)  # Invalid threshold
        
        result = settings_manager.save_config(invalid_config)
        
        assert result is False
        assert not settings_manager.config_file.exists()
    
    def test_get_current_config(self, settings_manager, sample_config):
        """Test getting current configuration."""
        # Initially should load default
        config1 = settings_manager.get_current_config()
        assert config1.confidence_threshold == 0.8
        
        # After saving, should return saved config
        settings_manager.save_config(sample_config)
        config2 = settings_manager.get_current_config()
        assert config2.confidence_threshold == 0.9
    
    def test_update_config(self, settings_manager):
        """Test updating specific configuration values."""
        # Load initial config
        settings_manager.load_config()
        
        # Update specific values
        result = settings_manager.update_config(
            confidence_threshold=0.95,
            throttle_delay_ms=3000
        )
        
        assert result is True
        
        # Verify updates
        config = settings_manager.get_current_config()
        assert config.confidence_threshold == 0.95
        assert config.throttle_delay_ms == 3000
        # Other values should remain default
        assert config.monitoring_enabled is True
    
    def test_update_config_rejects_invalid(self, settings_manager):
        """Test that update rejects invalid values."""
        settings_manager.load_config()
        
        result = settings_manager.update_config(confidence_threshold=2.0)  # Invalid
        
        assert result is False
    
    def test_reset_to_defaults(self, settings_manager, sample_config):
        """Test resetting configuration to defaults."""
        # Save custom config
        settings_manager.save_config(sample_config)
        
        # Reset to defaults
        result = settings_manager.reset_to_defaults()
        
        assert result is True
        
        # Verify reset
        config = settings_manager.get_current_config()
        assert config.confidence_threshold == 0.8  # Default
        assert config.audio_device_id is None  # Default
    
    def test_save_profile(self, settings_manager, sample_config):
        """Test saving configuration profile."""
        result = settings_manager.save_profile("test_profile", sample_config)
        
        assert result is True
        
        profile_file = settings_manager.profiles_dir / "test_profile.json"
        assert profile_file.exists()
        
        # Verify profile content
        with open(profile_file, 'r') as f:
            profile_data = json.load(f)
        
        assert profile_data['audio_device_id'] == "test_device"
        assert '_profile_metadata' in profile_data
        assert profile_data['_profile_metadata']['name'] == "test_profile"
    
    def test_save_profile_sanitizes_name(self, settings_manager, sample_config):
        """Test that profile names are sanitized for filesystem."""
        result = settings_manager.save_profile("test/profile<>name", sample_config)
        
        assert result is True
        
        # Should create file with sanitized name
        profile_file = settings_manager.profiles_dir / "testprofilename.json"
        assert profile_file.exists()
    
    def test_save_profile_rejects_empty_name(self, settings_manager, sample_config):
        """Test that empty profile names are rejected."""
        result = settings_manager.save_profile("", sample_config)
        assert result is False
        
        result = settings_manager.save_profile("   ", sample_config)
        assert result is False
    
    def test_list_profiles(self, settings_manager, sample_config):
        """Test listing available profiles."""
        # Initially no profiles
        profiles = settings_manager.list_profiles()
        assert profiles == []
        
        # Save some profiles
        settings_manager.save_profile("profile1", sample_config)
        settings_manager.save_profile("profile2", sample_config)
        
        profiles = settings_manager.list_profiles()
        assert sorted(profiles) == ["profile1", "profile2"]
    
    def test_load_profile(self, settings_manager, sample_config):
        """Test loading configuration profile."""
        # Save profile first
        settings_manager.save_profile("test_profile", sample_config)
        
        # Load profile
        loaded_config = settings_manager.load_profile("test_profile")
        
        assert loaded_config is not None
        assert loaded_config.audio_device_id == "test_device"
        assert loaded_config.confidence_threshold == 0.9
    
    def test_load_profile_nonexistent(self, settings_manager):
        """Test loading non-existent profile returns None."""
        result = settings_manager.load_profile("nonexistent")
        assert result is None
    
    def test_apply_profile(self, settings_manager, sample_config):
        """Test applying a profile as current configuration."""
        # Save profile
        settings_manager.save_profile("test_profile", sample_config)
        
        # Apply profile
        result = settings_manager.apply_profile("test_profile")
        
        assert result is True
        
        # Verify current config matches profile
        current_config = settings_manager.get_current_config()
        assert current_config.audio_device_id == "test_device"
        assert current_config.confidence_threshold == 0.9
    
    def test_delete_profile(self, settings_manager, sample_config):
        """Test deleting a profile."""
        # Save profile first
        settings_manager.save_profile("test_profile", sample_config)
        assert "test_profile" in settings_manager.list_profiles()
        
        # Delete profile
        result = settings_manager.delete_profile("test_profile")
        
        assert result is True
        assert "test_profile" not in settings_manager.list_profiles()
    
    def test_delete_profile_nonexistent(self, settings_manager):
        """Test deleting non-existent profile returns False."""
        result = settings_manager.delete_profile("nonexistent")
        assert result is False
    
    def test_export_config(self, settings_manager, sample_config, temp_config_dir):
        """Test exporting configuration."""
        settings_manager.save_config(sample_config)
        export_path = temp_config_dir / "export.json"
        
        result = settings_manager.export_config(export_path)
        
        assert result is True
        assert export_path.exists()
        
        # Verify export content
        with open(export_path, 'r') as f:
            export_data = json.load(f)
        
        assert 'config' in export_data
        assert 'exported_at' in export_data
        assert export_data['config']['audio_device_id'] == "test_device"
    
    def test_export_config_with_profiles(self, settings_manager, sample_config, temp_config_dir):
        """Test exporting configuration with profiles."""
        settings_manager.save_config(sample_config)
        settings_manager.save_profile("profile1", sample_config)
        
        export_path = temp_config_dir / "export.json"
        result = settings_manager.export_config(export_path, include_profiles=True)
        
        assert result is True
        
        # Verify profiles included
        with open(export_path, 'r') as f:
            export_data = json.load(f)
        
        assert 'profiles' in export_data
        assert 'profile1' in export_data['profiles']
    
    def test_import_config(self, settings_manager, sample_config, temp_config_dir):
        """Test importing configuration."""
        # Create export file
        export_data = {
            'config': sample_config.to_dict(),
            'exported_at': datetime.now().isoformat(),
            'version': '1.0'
        }
        
        import_path = temp_config_dir / "import.json"
        with open(import_path, 'w') as f:
            json.dump(export_data, f)
        
        # Import configuration
        result = settings_manager.import_config(import_path)
        
        assert result is True
        
        # Verify imported config
        current_config = settings_manager.get_current_config()
        assert current_config.audio_device_id == "test_device"
        assert current_config.confidence_threshold == 0.9
    
    def test_import_config_with_profiles(self, settings_manager, sample_config, temp_config_dir):
        """Test importing configuration with profiles."""
        # Create export file with profiles
        export_data = {
            'config': sample_config.to_dict(),
            'profiles': {
                'imported_profile': sample_config.to_dict()
            },
            'exported_at': datetime.now().isoformat(),
            'version': '1.0'
        }
        
        import_path = temp_config_dir / "import.json"
        with open(import_path, 'w') as f:
            json.dump(export_data, f)
        
        # Import configuration
        result = settings_manager.import_config(import_path)
        
        assert result is True
        assert "imported_profile" in settings_manager.list_profiles()
    
    def test_import_config_invalid_file(self, settings_manager, temp_config_dir):
        """Test importing invalid configuration file."""
        # Create invalid import file
        import_path = temp_config_dir / "invalid.json"
        with open(import_path, 'w') as f:
            f.write("invalid json")
        
        result = settings_manager.import_config(import_path)
        assert result is False
    
    def test_import_config_missing_file(self, settings_manager, temp_config_dir):
        """Test importing non-existent file."""
        import_path = temp_config_dir / "missing.json"
        result = settings_manager.import_config(import_path)
        assert result is False
    
    def test_get_config_info(self, settings_manager, sample_config):
        """Test getting configuration information."""
        settings_manager.save_config(sample_config)
        settings_manager.save_profile("test_profile", sample_config)
        
        info = settings_manager.get_config_info()
        
        assert 'config_file' in info
        assert 'config_exists' in info
        assert 'available_profiles' in info
        assert 'validation_errors' in info
        assert 'is_valid' in info
        
        assert info['config_exists'] is True
        assert "test_profile" in info['available_profiles']
        assert info['is_valid'] is True
        assert len(info['validation_errors']) == 0
    
    @patch('src.cs2_alttab.settings_manager.logger')
    def test_error_handling_and_logging(self, mock_logger, settings_manager):
        """Test error handling and logging throughout the class."""
        # Test with permission error simulation
        with patch('builtins.open', side_effect=PermissionError("Access denied")):
            result = settings_manager.save_config(AppConfig())
            assert result is False
            mock_logger.error.assert_called()
        
        # Test with JSON decode error
        with patch('json.load', side_effect=json.JSONDecodeError("Invalid", "", 0)):
            config = settings_manager.load_config()
            assert isinstance(config, AppConfig)  # Should return default
            mock_logger.error.assert_called()
    
    def test_concurrent_access(self, settings_manager, sample_config):
        """Test thread safety of settings manager operations."""
        import threading
        import time
        
        results = []
        errors = []
        
        def save_config_worker(config_id):
            try:
                config = AppConfig(audio_device_id=f"device_{config_id}")
                result = settings_manager.save_config(config)
                results.append((config_id, result))
            except Exception as e:
                errors.append((config_id, e))
        
        # Start multiple threads
        threads = []
        for i in range(5):
            thread = threading.Thread(target=save_config_worker, args=(i,))
            threads.append(thread)
            thread.start()
        
        # Wait for all threads
        for thread in threads:
            thread.join()
        
        # Check results
        assert len(errors) == 0, f"Errors occurred: {errors}"
        assert len(results) == 5
        
        # Final config should be from one of the threads
        final_config = settings_manager.get_current_config()
        assert final_config.audio_device_id.startswith("device_")


if __name__ == "__main__":
    pytest.main([__file__])