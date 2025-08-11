"""
Tests for the AudioDeviceManager class.

Tests device enumeration, selection, validation, and monitoring functionality.
"""

import pytest
import time
import threading
from unittest.mock import patch, MagicMock, PropertyMock
from typing import List, Dict, Any

from src.cs2_alttab.audio_device_manager import (
    AudioDeviceManager, AudioDevice, DeviceState, DeviceType
)


class TestAudioDevice:
    """Test cases for AudioDevice data class."""
    
    def test_audio_device_creation(self):
        """Test creating AudioDevice instance."""
        device = AudioDevice(
            device_id="test_device",
            name="Test Device",
            description="Test audio device",
            device_type=DeviceType.RENDER,
            state=DeviceState.ACTIVE,
            is_default=True,
            is_default_communications=False,
            volume_level=0.8,
            is_muted=False
        )
        
        assert device.device_id == "test_device"
        assert device.name == "Test Device"
        assert device.device_type == DeviceType.RENDER
        assert device.state == DeviceState.ACTIVE
        assert device.is_default is True
        assert device.volume_level == 0.8
        assert device.is_muted is False
    
    def test_audio_device_to_dict(self):
        """Test converting AudioDevice to dictionary."""
        device = AudioDevice(
            device_id="test_device",
            name="Test Device",
            description="Test description",
            device_type=DeviceType.RENDER,
            state=DeviceState.ACTIVE,
            is_default=True,
            is_default_communications=False
        )
        
        device_dict = device.to_dict()
        
        assert device_dict['device_id'] == "test_device"
        assert device_dict['name'] == "Test Device"
        assert device_dict['device_type'] == "render"
        assert device_dict['state'] == "active"
        assert device_dict['is_default'] is True
    
    def test_audio_device_from_dict(self):
        """Test creating AudioDevice from dictionary."""
        device_dict = {
            'device_id': "test_device",
            'name': "Test Device",
            'description': "Test description",
            'device_type': "render",
            'state': "active",
            'is_default': True,
            'is_default_communications': False,
            'volume_level': 0.8,
            'is_muted': False
        }
        
        device = AudioDevice.from_dict(device_dict)
        
        assert device.device_id == "test_device"
        assert device.name == "Test Device"
        assert device.device_type == DeviceType.RENDER
        assert device.state == DeviceState.ACTIVE
        assert device.volume_level == 0.8


class TestAudioDeviceManager:
    """Test cases for AudioDeviceManager functionality."""
    
    @pytest.fixture
    def device_manager(self):
        """Create AudioDeviceManager instance for testing."""
        return AudioDeviceManager()
    
    @pytest.fixture
    def mock_devices(self):
        """Create mock device list for testing."""
        return [
            AudioDevice(
                device_id="device_1",
                name="Speakers",
                description="Default speakers",
                device_type=DeviceType.RENDER,
                state=DeviceState.ACTIVE,
                is_default=True,
                is_default_communications=True,
                volume_level=0.8,
                is_muted=False
            ),
            AudioDevice(
                device_id="device_2",
                name="Headphones",
                description="USB headphones",
                device_type=DeviceType.RENDER,
                state=DeviceState.ACTIVE,
                is_default=False,
                is_default_communications=False,
                volume_level=0.6,
                is_muted=False
            ),
            AudioDevice(
                device_id="device_3",
                name="Microphone",
                description="Built-in microphone",
                device_type=DeviceType.CAPTURE,
                state=DeviceState.ACTIVE,
                is_default=True,
                is_default_communications=True
            ),
            AudioDevice(
                device_id="device_4",
                name="Disabled Speaker",
                description="Disabled audio device",
                device_type=DeviceType.RENDER,
                state=DeviceState.DISABLED,
                is_default=False,
                is_default_communications=False
            )
        ]
    
    def test_init(self, device_manager):
        """Test AudioDeviceManager initialization."""
        assert device_manager._devices_cache == {}
        assert device_manager._cache_timestamp == 0
        assert device_manager._cache_duration == 5.0
        assert device_manager._lock is not None
    
    @patch('src.cs2_alttab.audio_device_manager.PYCAW_AVAILABLE', False)
    def test_enumerate_devices_fallback(self, device_manager):
        """Test device enumeration with fallback method."""
        devices = device_manager.enumerate_devices()
        
        assert len(devices) == 1
        assert devices[0].device_id == "default"
        assert devices[0].name == "Default Audio Device"
        assert devices[0].device_type == DeviceType.RENDER
        assert devices[0].is_default is True
    
    def test_enumerate_devices_with_cache(self, device_manager, mock_devices):
        """Test device enumeration with caching."""
        with patch.object(device_manager, '_enumerate_devices_internal', return_value=mock_devices):
            # First call should populate cache
            devices1 = device_manager.enumerate_devices()
            assert len(devices1) == 4
            
            # Second call should use cache
            devices2 = device_manager.enumerate_devices()
            assert len(devices2) == 4
            assert devices1 == devices2
    
    def test_enumerate_devices_refresh_cache(self, device_manager, mock_devices):
        """Test forcing cache refresh."""
        with patch.object(device_manager, '_enumerate_devices_internal', return_value=mock_devices) as mock_enum:
            # First call
            device_manager.enumerate_devices()
            assert mock_enum.call_count == 1
            
            # Second call without refresh should use cache
            device_manager.enumerate_devices()
            assert mock_enum.call_count == 1
            
            # Third call with refresh should call enumerate again
            device_manager.enumerate_devices(refresh_cache=True)
            assert mock_enum.call_count == 2
    
    def test_enumerate_devices_filter_by_type(self, device_manager, mock_devices):
        """Test filtering devices by type."""
        with patch.object(device_manager, '_enumerate_devices_internal', return_value=mock_devices):
            # Filter render devices
            render_devices = device_manager.enumerate_devices(DeviceType.RENDER)
            assert len(render_devices) == 3  # Including disabled one
            assert all(d.device_type == DeviceType.RENDER for d in render_devices)
            
            # Filter capture devices
            capture_devices = device_manager.enumerate_devices(DeviceType.CAPTURE)
            assert len(capture_devices) == 1
            assert all(d.device_type == DeviceType.CAPTURE for d in capture_devices)
    
    def test_get_device_by_id(self, device_manager, mock_devices):
        """Test getting device by ID."""
        with patch.object(device_manager, '_enumerate_devices_internal', return_value=mock_devices):
            # Existing device
            device = device_manager.get_device_by_id("device_1")
            assert device is not None
            assert device.name == "Speakers"
            
            # Non-existent device
            device = device_manager.get_device_by_id("nonexistent")
            assert device is None
    
    def test_get_default_device(self, device_manager, mock_devices):
        """Test getting default device."""
        with patch.object(device_manager, '_enumerate_devices_internal', return_value=mock_devices):
            # Default render device
            default_render = device_manager.get_default_device(DeviceType.RENDER)
            assert default_render is not None
            assert default_render.name == "Speakers"
            assert default_render.is_default is True
            
            # Default capture device
            default_capture = device_manager.get_default_device(DeviceType.CAPTURE)
            assert default_capture is not None
            assert default_capture.name == "Microphone"
            assert default_capture.is_default is True
    
    def test_get_default_device_fallback(self, device_manager):
        """Test getting default device when no default is marked."""
        non_default_devices = [
            AudioDevice(
                device_id="device_1",
                name="Device 1",
                description="Test device",
                device_type=DeviceType.RENDER,
                state=DeviceState.ACTIVE,
                is_default=False,
                is_default_communications=False
            )
        ]
        
        with patch.object(device_manager, '_enumerate_devices_internal', return_value=non_default_devices):
            default_device = device_manager.get_default_device(DeviceType.RENDER)
            assert default_device is not None
            assert default_device.name == "Device 1"  # Should return first available
    
    def test_get_default_device_no_devices(self, device_manager):
        """Test getting default device when no devices available."""
        with patch.object(device_manager, '_enumerate_devices_internal', return_value=[]):
            default_device = device_manager.get_default_device(DeviceType.RENDER)
            assert default_device is None
    
    def test_get_device_names(self, device_manager, mock_devices):
        """Test getting device names."""
        with patch.object(device_manager, '_enumerate_devices_internal', return_value=mock_devices):
            # All device names
            all_names = device_manager.get_device_names()
            expected_names = ["Speakers", "Headphones", "Microphone", "Disabled Speaker"]
            assert sorted(all_names) == sorted(expected_names)
            
            # Render device names only
            render_names = device_manager.get_device_names(DeviceType.RENDER)
            expected_render = ["Speakers", "Headphones", "Disabled Speaker"]
            assert sorted(render_names) == sorted(expected_render)
    
    def test_get_device_choices(self, device_manager, mock_devices):
        """Test getting device choices for UI."""
        with patch.object(device_manager, '_enumerate_devices_internal', return_value=mock_devices):
            choices = device_manager.get_device_choices(DeviceType.RENDER)
            
            assert len(choices) == 3
            
            # Check that default device is marked
            device_ids, display_names = zip(*choices)
            assert "device_1" in device_ids
            
            # Find the default device choice
            default_choice = next((name for id_, name in choices if id_ == "device_1"), None)
            assert default_choice is not None
            assert "(Default)" in default_choice
            
            # Check disabled device is marked
            disabled_choice = next((name for id_, name in choices if id_ == "device_4"), None)
            assert disabled_choice is not None
            assert "(disabled)" in disabled_choice
    
    def test_validate_device_id(self, device_manager, mock_devices):
        """Test device ID validation."""
        with patch.object(device_manager, '_enumerate_devices_internal', return_value=mock_devices):
            # Valid active device
            assert device_manager.validate_device_id("device_1") is True
            
            # Valid but disabled device
            assert device_manager.validate_device_id("device_4") is False
            
            # Invalid device ID
            assert device_manager.validate_device_id("nonexistent") is False
            
            # Empty device ID
            assert device_manager.validate_device_id("") is False
            assert device_manager.validate_device_id(None) is False
    
    def test_get_device_info(self, device_manager, mock_devices):
        """Test getting detailed device information."""
        with patch.object(device_manager, '_enumerate_devices_internal', return_value=mock_devices):
            # Existing device
            info = device_manager.get_device_info("device_1")
            
            assert 'device_id' in info
            assert 'name' in info
            assert 'is_available' in info
            assert 'last_checked' in info
            
            assert info['device_id'] == "device_1"
            assert info['name'] == "Speakers"
            assert info['is_available'] is True
            
            # Non-existent device
            info = device_manager.get_device_info("nonexistent")
            assert 'error' in info
    
    def test_refresh_devices(self, device_manager, mock_devices):
        """Test forcing device refresh."""
        with patch.object(device_manager, '_enumerate_devices_internal', return_value=mock_devices):
            count = device_manager.refresh_devices()
            assert count == 4
            
            # Cache should be updated
            assert len(device_manager._devices_cache) == 4
    
    def test_monitor_device_changes(self, device_manager):
        """Test device change monitoring."""
        callback_calls = []
        
        def test_callback(current, previous):
            callback_calls.append((current, previous))
        
        # Mock device enumeration to simulate changes
        call_count = 0
        def mock_enumerate(refresh_cache=False):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return [AudioDevice("device_1", "Device 1", "Desc", DeviceType.RENDER, 
                                  DeviceState.ACTIVE, True, True)]
            else:
                return [
                    AudioDevice("device_1", "Device 1", "Desc", DeviceType.RENDER, 
                              DeviceState.ACTIVE, True, True),
                    AudioDevice("device_2", "Device 2", "Desc", DeviceType.RENDER, 
                              DeviceState.ACTIVE, False, False)
                ]
        
        with patch.object(device_manager, 'enumerate_devices', side_effect=mock_enumerate):
            # Start monitoring with short interval
            device_manager.monitor_device_changes(test_callback, interval=0.1)
            
            # Wait for a few monitoring cycles
            time.sleep(0.3)
            
            # Should have detected the change
            assert len(callback_calls) > 0
    
    def test_get_system_audio_info(self, device_manager, mock_devices):
        """Test getting system audio information."""
        with patch.object(device_manager, '_enumerate_devices_internal', return_value=mock_devices):
            info = device_manager.get_system_audio_info()
            
            assert 'total_devices' in info
            assert 'render_devices' in info
            assert 'capture_devices' in info
            assert 'default_render_device' in info
            assert 'default_capture_device' in info
            assert 'pycaw_available' in info
            
            assert info['total_devices'] == 4
            assert info['render_devices'] == 3
            assert info['capture_devices'] == 1
            assert info['default_render_device'] == "Speakers"
            assert info['default_capture_device'] == "Microphone"
    
    def test_cache_expiration(self, device_manager, mock_devices):
        """Test that device cache expires after specified duration."""
        # Set short cache duration for testing
        device_manager._cache_duration = 0.1
        
        with patch.object(device_manager, '_enumerate_devices_internal', return_value=mock_devices) as mock_enum:
            # First call should populate cache
            device_manager.enumerate_devices()
            assert mock_enum.call_count == 1
            
            # Immediate second call should use cache
            device_manager.enumerate_devices()
            assert mock_enum.call_count == 1
            
            # Wait for cache to expire
            time.sleep(0.2)
            
            # Third call should refresh cache
            device_manager.enumerate_devices()
            assert mock_enum.call_count == 2
    
    def test_thread_safety(self, device_manager, mock_devices):
        """Test thread safety of device manager operations."""
        with patch.object(device_manager, '_enumerate_devices_internal', return_value=mock_devices):
            results = []
            errors = []
            
            def enumerate_worker():
                try:
                    devices = device_manager.enumerate_devices()
                    results.append(len(devices))
                except Exception as e:
                    errors.append(e)
            
            # Start multiple threads
            threads = []
            for _ in range(10):
                thread = threading.Thread(target=enumerate_worker)
                threads.append(thread)
                thread.start()
            
            # Wait for all threads
            for thread in threads:
                thread.join()
            
            # Check results
            assert len(errors) == 0, f"Errors occurred: {errors}"
            assert len(results) == 10
            assert all(count == 4 for count in results)
    
    @patch('src.cs2_alttab.audio_device_manager.PYCAW_AVAILABLE', True)
    @patch('src.cs2_alttab.audio_device_manager.AudioUtilities')
    def test_enumerate_with_pycaw_success(self, mock_audio_utils, device_manager):
        """Test successful device enumeration with pycaw."""
        # Mock pycaw components
        mock_speakers = MagicMock()
        mock_audio_utils.GetSpeakers.return_value = mock_speakers
        
        # Mock volume interface
        mock_volume = MagicMock()
        mock_volume.GetMasterScalarVolume.return_value = 0.8
        mock_volume.GetMute.return_value = False
        
        mock_interface = MagicMock()
        mock_interface.QueryInterface.return_value = mock_volume
        mock_speakers.Activate.return_value = mock_interface
        
        devices = device_manager._enumerate_with_pycaw()
        
        assert len(devices) == 1
        assert devices[0].device_id == "default_render"
        assert devices[0].volume_level == 0.8
        assert devices[0].is_muted is False
    
    @patch('src.cs2_alttab.audio_device_manager.PYCAW_AVAILABLE', True)
    @patch('src.cs2_alttab.audio_device_manager.AudioUtilities')
    def test_enumerate_with_pycaw_error(self, mock_audio_utils, device_manager):
        """Test pycaw enumeration with error fallback."""
        # Mock pycaw to raise exception
        mock_audio_utils.GetSpeakers.side_effect = Exception("WASAPI error")
        
        with patch.object(device_manager, '_enumerate_fallback') as mock_fallback:
            mock_fallback.return_value = [AudioDevice("fallback", "Fallback", "Desc", 
                                                     DeviceType.RENDER, DeviceState.ACTIVE, 
                                                     True, True)]
            
            devices = device_manager._enumerate_with_pycaw()
            
            assert len(devices) == 1
            assert devices[0].device_id == "fallback"
            mock_fallback.assert_called_once()
    
    @patch('src.cs2_alttab.audio_device_manager.logger')
    def test_error_handling_and_logging(self, mock_logger, device_manager):
        """Test error handling and logging throughout the class."""
        # Test with exception in enumerate_devices_internal
        with patch.object(device_manager, '_enumerate_devices_internal', 
                         side_effect=Exception("Test error")):
            info = device_manager.get_system_audio_info()
            assert 'error' in info
            mock_logger.error.assert_called()


if __name__ == "__main__":
    pytest.main([__file__])