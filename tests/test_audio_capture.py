"""
Unit tests for audio capture functionality.

Tests the WASAPICapture class and AudioBuffer class for proper initialization,
device handling, and audio data processing.
"""

import pytest
import numpy as np
import threading
import time
from unittest.mock import Mock, patch, MagicMock
from typing import List, Optional

from src.cs2_alttab.audio_capture import AudioBuffer, WASAPICapture, AudioDevice
from src.cs2_alttab.models import AppConfig
from src.cs2_alttab.logging_config import AudioCaptureError


class TestAudioBuffer:
    """Test cases for AudioBuffer class."""
    
    def test_init_default_params(self):
        """Test AudioBuffer initialization with default parameters."""
        buffer = AudioBuffer()
        
        assert buffer.sample_rate == 44100
        assert buffer.channels == 2
        assert buffer.capacity_samples == int(5.0 * 44100)
        assert buffer.available_samples() == 0
    
    def test_init_custom_params(self):
        """Test AudioBuffer initialization with custom parameters."""
        buffer = AudioBuffer(capacity_seconds=2.0, sample_rate=48000, channels=1)
        
        assert buffer.sample_rate == 48000
        assert buffer.channels == 1
        assert buffer.capacity_samples == int(2.0 * 48000)
        assert buffer.available_samples() == 0
    
    def test_write_read_basic(self):
        """Test basic write and read operations."""
        buffer = AudioBuffer(capacity_seconds=1.0, sample_rate=1000, channels=2)
        
        # Create test data
        test_data = np.random.rand(100, 2).astype(np.float32)
        
        # Write data
        success = buffer.write(test_data)
        assert success is True
        assert buffer.available_samples() == 100
        
        # Read data
        read_data = buffer.read(100)
        assert read_data is not None
        assert read_data.shape == (100, 2)
        assert np.allclose(read_data, test_data)
        assert buffer.available_samples() == 0
    
    def test_write_mono_to_stereo(self):
        """Test automatic mono to stereo conversion."""
        buffer = AudioBuffer(capacity_seconds=1.0, sample_rate=1000, channels=2)
        
        # Create mono test data
        mono_data = np.random.rand(50, 1).astype(np.float32)
        
        # Write mono data to stereo buffer
        success = buffer.write(mono_data)
        assert success is True
        assert buffer.available_samples() == 50
        
        # Read and verify stereo conversion
        read_data = buffer.read(50)
        assert read_data is not None
        assert read_data.shape == (50, 2)
        # Both channels should be identical
        assert np.allclose(read_data[:, 0], read_data[:, 1])
    
    def test_write_stereo_to_mono(self):
        """Test automatic stereo to mono conversion."""
        buffer = AudioBuffer(capacity_seconds=1.0, sample_rate=1000, channels=1)
        
        # Create stereo test data
        stereo_data = np.random.rand(50, 2).astype(np.float32)
        
        # Write stereo data to mono buffer
        success = buffer.write(stereo_data)
        assert success is True
        assert buffer.available_samples() == 50
        
        # Read and verify mono conversion
        read_data = buffer.read(50)
        assert read_data is not None
        assert read_data.shape == (50, 1)
        # Should be average of both channels
        expected_mono = np.mean(stereo_data, axis=1, keepdims=True)
        assert np.allclose(read_data, expected_mono)
    
    def test_circular_buffer_wrap(self):
        """Test circular buffer wrap-around behavior."""
        buffer = AudioBuffer(capacity_seconds=0.1, sample_rate=1000, channels=1)  # 100 samples
        
        # Fill buffer completely
        data1 = np.ones((100, 1), dtype=np.float32)
        success = buffer.write(data1)
        assert success is True
        assert buffer.available_samples() == 100
        
        # Read half
        read1 = buffer.read(50)
        assert read1 is not None
        assert buffer.available_samples() == 50
        
        # Write more data (should wrap around)
        data2 = np.full((75, 1), 2.0, dtype=np.float32)
        success = buffer.write(data2)
        assert success is True
        assert buffer.available_samples() == 100  # Should be at capacity
        
        # Read all and verify wrap-around worked
        read2 = buffer.read(100)
        assert read2 is not None
        # First 25 samples should be 1.0 (remaining from data1)
        # Next 75 samples should be 2.0 (from data2)
        assert np.allclose(read2[:25], 1.0)
        assert np.allclose(read2[25:], 2.0)
    
    def test_buffer_overflow(self):
        """Test buffer overflow handling."""
        buffer = AudioBuffer(capacity_seconds=0.05, sample_rate=1000, channels=1)  # 50 samples
        
        # Write data that exceeds capacity
        large_data = np.random.rand(100, 1).astype(np.float32)
        success = buffer.write(large_data)
        assert success is True
        
        # Buffer should be at capacity
        assert buffer.available_samples() == 50
        
        # Should have recorded overflow
        stats = buffer.get_stats()
        assert stats['overflow_count'] > 0
    
    def test_read_insufficient_data(self):
        """Test reading when insufficient data available."""
        buffer = AudioBuffer(capacity_seconds=1.0, sample_rate=1000, channels=1)
        
        # Write small amount of data
        small_data = np.random.rand(10, 1).astype(np.float32)
        buffer.write(small_data)
        
        # Try to read more than available
        read_data = buffer.read(50)
        assert read_data is None
        
        # Should record underrun
        stats = buffer.get_stats()
        assert stats['underrun_count'] > 0
    
    def test_peek_operation(self):
        """Test peek operation (read without consuming)."""
        buffer = AudioBuffer(capacity_seconds=1.0, sample_rate=1000, channels=1)
        
        # Write test data
        test_data = np.random.rand(50, 1).astype(np.float32)
        buffer.write(test_data)
        
        # Peek at data
        peek_data = buffer.peek(30)
        assert peek_data is not None
        assert peek_data.shape == (30, 1)
        assert buffer.available_samples() == 50  # Should not consume
        
        # Peek again should return same data
        peek_data2 = buffer.peek(30)
        assert np.allclose(peek_data, peek_data2)
        
        # Read should return same data as peek
        read_data = buffer.read(30)
        assert np.allclose(peek_data, read_data)
        assert buffer.available_samples() == 20
    
    def test_clear_operation(self):
        """Test buffer clear operation."""
        buffer = AudioBuffer(capacity_seconds=1.0, sample_rate=1000, channels=1)
        
        # Write some data
        test_data = np.random.rand(100, 1).astype(np.float32)
        buffer.write(test_data)
        assert buffer.available_samples() == 100
        
        # Clear buffer
        buffer.clear()
        assert buffer.available_samples() == 0
        
        # Should not be able to read anything
        read_data = buffer.read(10)
        assert read_data is None
    
    def test_thread_safety(self):
        """Test thread safety of buffer operations."""
        buffer = AudioBuffer(capacity_seconds=1.0, sample_rate=1000, channels=1)
        
        # Shared state for threads
        write_count = [0]
        read_count = [0]
        errors = []
        
        def writer():
            """Writer thread function."""
            try:
                for i in range(100):
                    data = np.full((10, 1), i, dtype=np.float32)
                    if buffer.write(data):
                        write_count[0] += 1
                    time.sleep(0.001)
            except Exception as e:
                errors.append(f"Writer error: {e}")
        
        def reader():
            """Reader thread function."""
            try:
                for _ in range(50):
                    data = buffer.read(20)
                    if data is not None:
                        read_count[0] += 1
                    time.sleep(0.002)
            except Exception as e:
                errors.append(f"Reader error: {e}")
        
        # Start threads
        write_thread = threading.Thread(target=writer)
        read_thread = threading.Thread(target=reader)
        
        write_thread.start()
        read_thread.start()
        
        # Wait for completion
        write_thread.join(timeout=5.0)
        read_thread.join(timeout=5.0)
        
        # Check for errors
        assert len(errors) == 0, f"Thread errors: {errors}"
        assert write_count[0] > 0
        assert read_count[0] > 0
    
    def test_get_stats(self):
        """Test statistics reporting."""
        buffer = AudioBuffer(capacity_seconds=1.0, sample_rate=1000, channels=2)
        
        # Initial stats
        stats = buffer.get_stats()
        assert stats['capacity_samples'] == 1000
        assert stats['available_samples'] == 0
        assert stats['utilization'] == 0.0
        assert stats['overflow_count'] == 0
        assert stats['underrun_count'] == 0
        assert stats['sample_rate'] == 1000
        assert stats['channels'] == 2
        
        # Write some data
        test_data = np.random.rand(500, 2).astype(np.float32)
        buffer.write(test_data)
        
        # Updated stats
        stats = buffer.get_stats()
        assert stats['available_samples'] == 500
        assert stats['utilization'] == 0.5


class TestWASAPICapture:
    """Test cases for WASAPICapture class."""
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return AppConfig(
            audio_device_id=None,
            confidence_threshold=0.8,
            throttle_delay_ms=2000
        )
    
    @patch('src.cs2_alttab.audio_capture.WINDOWS_AVAILABLE', True)
    def test_init_success(self, config):
        """Test successful initialization."""
        # Mock the Windows imports at module level
        with patch.dict('sys.modules', {
            'win32api': Mock(),
            'win32con': Mock(),
            'win32gui': Mock(),
            'pycaw.pycaw': Mock(),
            'comtypes': Mock(),
            'ctypes': Mock()
        }):
            capture = WASAPICapture(config)
            
            assert capture.config == config
            assert capture.sample_rate == 44100
            assert capture.channels == 2
            assert not capture.is_capturing()
            assert isinstance(capture.audio_buffer, AudioBuffer)
    
    @patch('src.cs2_alttab.audio_capture.WINDOWS_AVAILABLE', False)
    def test_init_windows_not_available(self, config):
        """Test initialization when Windows libraries not available."""
        with pytest.raises(AudioCaptureError, match="Windows audio libraries not available"):
            WASAPICapture(config)
    
    @patch('src.cs2_alttab.audio_capture.WINDOWS_AVAILABLE', True)
    @patch('src.cs2_alttab.audio_capture.AudioUtilities')
    @patch('comtypes.CoInitialize')
    @patch('comtypes.CoUninitialize')
    def test_enumerate_devices(self, mock_co_uninit, mock_co_init, mock_audio_utils, config):
        """Test device enumeration."""
        # Mock device enumerator
        mock_device = Mock()
        mock_device.GetId.return_value = "device_id_1"
        
        mock_prop_store = Mock()
        mock_name_prop = Mock()
        mock_name_prop.GetValue.return_value = "Test Device"
        mock_prop_store.GetValue.return_value = mock_name_prop
        mock_device.OpenPropertyStore.return_value = mock_prop_store
        
        mock_audio_client = Mock()
        mock_mix_format = Mock()
        mock_mix_format.nSamplesPerSec = 48000
        mock_mix_format.nChannels = 2
        mock_audio_client.GetMixFormat.return_value = mock_mix_format
        mock_device.Activate.return_value = mock_audio_client
        
        mock_collection = Mock()
        mock_collection.GetCount.return_value = 1
        mock_collection.Item.return_value = mock_device
        
        mock_enumerator = Mock()
        mock_enumerator.EnumAudioEndpoints.return_value = mock_collection
        
        mock_default_device = Mock()
        mock_default_device.GetId.return_value = "device_id_1"
        
        mock_audio_utils.GetDeviceEnumerator.return_value = mock_enumerator
        mock_audio_utils.GetDefaultAudioEndpoint.return_value = mock_default_device
        
        # Test enumeration
        capture = WASAPICapture(config)
        devices = capture.enumerate_devices()
        
        assert len(devices) == 1
        assert devices[0].id == "device_id_1"
        assert devices[0].name == "Test Device"
        assert devices[0].is_default is True
        assert devices[0].sample_rate == 48000
        assert devices[0].channels == 2
    
    @patch('src.cs2_alttab.audio_capture.WINDOWS_AVAILABLE', True)
    @patch('src.cs2_alttab.audio_capture.AudioUtilities')
    @patch('comtypes.CoInitialize')
    @patch('comtypes.CoUninitialize')
    def test_select_device_default(self, mock_co_uninit, mock_co_init, mock_audio_utils, config):
        """Test selecting default device."""
        mock_device = Mock()
        mock_prop_store = Mock()
        mock_name_prop = Mock()
        mock_name_prop.GetValue.return_value = "Default Device"
        mock_prop_store.GetValue.return_value = mock_name_prop
        mock_device.OpenPropertyStore.return_value = mock_prop_store
        
        mock_audio_utils.GetDefaultAudioEndpoint.return_value = mock_device
        
        capture = WASAPICapture(config)
        success = capture.select_device(None)
        
        assert success is True
        assert capture._device == mock_device
    
    @patch('src.cs2_alttab.audio_capture.WINDOWS_AVAILABLE', True)
    @patch('src.cs2_alttab.audio_capture.AudioUtilities')
    @patch('comtypes.CoInitialize')
    @patch('comtypes.CoUninitialize')
    def test_select_device_specific(self, mock_co_uninit, mock_co_init, mock_audio_utils, config):
        """Test selecting specific device by ID."""
        mock_device = Mock()
        mock_prop_store = Mock()
        mock_name_prop = Mock()
        mock_name_prop.GetValue.return_value = "Specific Device"
        mock_prop_store.GetValue.return_value = mock_name_prop
        mock_device.OpenPropertyStore.return_value = mock_prop_store
        
        mock_enumerator = Mock()
        mock_enumerator.GetDevice.return_value = mock_device
        mock_audio_utils.GetDeviceEnumerator.return_value = mock_enumerator
        
        capture = WASAPICapture(config)
        success = capture.select_device("specific_device_id")
        
        assert success is True
        assert capture._device == mock_device
        mock_enumerator.GetDevice.assert_called_once_with("specific_device_id")
    
    @patch('src.cs2_alttab.audio_capture.WINDOWS_AVAILABLE', True)
    def test_callback_registration(self, config):
        """Test audio data callback registration."""
        with patch.dict('sys.modules', {
            'win32api': Mock(),
            'win32con': Mock(),
            'win32gui': Mock(),
            'pycaw.pycaw': Mock(),
            'comtypes': Mock(),
            'ctypes': Mock()
        }):
            capture = WASAPICapture(config)
                
            # Test callback registration
            callback1 = Mock()
            callback2 = Mock()
            
            capture.register_data_callback(callback1)
            assert len(capture._data_callbacks) == 1
            
            capture.register_data_callback(callback2)
            assert len(capture._data_callbacks) == 2
            
            # Test callback unregistration
            capture.unregister_data_callback(callback1)
            assert len(capture._data_callbacks) == 1
            assert callback2 in capture._data_callbacks
            assert callback1 not in capture._data_callbacks
    
    @patch('src.cs2_alttab.audio_capture.WINDOWS_AVAILABLE', True)
    def test_get_audio_level(self, config):
        """Test audio level calculation."""
        with patch.dict('sys.modules', {
            'win32api': Mock(),
            'win32con': Mock(),
            'win32gui': Mock(),
            'pycaw.pycaw': Mock(),
            'comtypes': Mock(),
            'ctypes': Mock()
        }):
            capture = WASAPICapture(config)
                
            # Initially should be 0
            level = capture.get_audio_level()
            assert level == 0.0
            
            # Add some test data to buffer
            test_data = np.random.rand(1000, 2).astype(np.float32) * 0.5
            capture.audio_buffer.write(test_data)
            
            # Should now have non-zero level
            level = capture.get_audio_level()
            assert 0.0 < level <= 1.0
    
    @patch('src.cs2_alttab.audio_capture.WINDOWS_AVAILABLE', True)
    def test_get_capture_stats(self, config):
        """Test capture statistics."""
        with patch.dict('sys.modules', {
            'win32api': Mock(),
            'win32con': Mock(),
            'win32gui': Mock(),
            'pycaw.pycaw': Mock(),
            'comtypes': Mock(),
            'ctypes': Mock()
        }):
            capture = WASAPICapture(config)
                
            stats = capture.get_capture_stats()
            
            assert 'is_capturing' in stats
            assert 'sample_rate' in stats
            assert 'channels' in stats
            assert 'callback_count' in stats
            assert 'audio_level' in stats
            assert 'buffer_stats' in stats
            
            assert stats['is_capturing'] is False
            assert stats['sample_rate'] == 44100
            assert stats['channels'] == 2
            assert stats['callback_count'] == 0
    
    @patch('src.cs2_alttab.audio_capture.WINDOWS_AVAILABLE', True)
    def test_vac_safety_measures(self, config):
        """Test VAC safety - ensure read-only audio access."""
        with patch.dict('sys.modules', {
            'win32api': Mock(),
            'win32con': Mock(),
            'win32gui': Mock(),
            'pycaw.pycaw': Mock(),
            'comtypes': Mock(),
            'ctypes': Mock()
        }):
            capture = WASAPICapture(config)
                
            # Mock audio data callback to verify read-only access
            original_data = np.random.rand(100, 2).astype(np.float32)
            callback_data = []
            
            def test_callback(audio_data):
                # Store copy of data
                callback_data.append(audio_data.copy())
                # Try to modify data (should not affect original)
                audio_data.fill(999.0)
            
            capture.register_data_callback(test_callback)
            
            # Simulate calling callback with audio data
            capture._call_data_callbacks(original_data)
            
            # Verify callback received data
            assert len(callback_data) == 1
            
            # Original data should be unchanged (VAC safety)
            assert not np.any(original_data == 999.0)
            
            # Callback received correct data
            assert np.allclose(callback_data[0], original_data)


class TestAudioDevice:
    """Test cases for AudioDevice dataclass."""
    
    def test_audio_device_creation(self):
        """Test AudioDevice creation and properties."""
        device = AudioDevice(
            id="test_id",
            name="Test Device",
            is_default=True,
            is_active=True,
            sample_rate=48000,
            channels=2
        )
        
        assert device.id == "test_id"
        assert device.name == "Test Device"
        assert device.is_default is True
        assert device.is_active is True
        assert device.sample_rate == 48000
        assert device.channels == 2


if __name__ == "__main__":
    pytest.main([__file__])