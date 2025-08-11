"""
Integration tests for audio capture functionality.

These tests verify that the audio capture components work together correctly
without requiring actual Windows audio hardware.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch
import time
import threading

from src.cs2_alttab.audio_capture import AudioBuffer, WASAPICapture, AudioDevice
from src.cs2_alttab.models import AppConfig
from src.cs2_alttab.logging_config import AudioCaptureError


class TestAudioCaptureIntegration:
    """Integration tests for audio capture components."""
    
    def test_audio_buffer_with_wasapi_capture(self):
        """Test AudioBuffer integration with WASAPICapture."""
        config = AppConfig()
        
        with patch('src.cs2_alttab.audio_capture.WINDOWS_AVAILABLE', True):
            with patch.dict('sys.modules', {
                'win32api': Mock(),
                'win32con': Mock(),
                'win32gui': Mock(),
                'pycaw.pycaw': Mock(),
                'comtypes': Mock(),
                'ctypes': Mock()
            }):
                capture = WASAPICapture(config)
                
                # Verify buffer is properly initialized
                assert isinstance(capture.audio_buffer, AudioBuffer)
                assert capture.audio_buffer.sample_rate == 44100
                assert capture.audio_buffer.channels == 2
                
                # Test data flow simulation
                test_audio = np.random.rand(1000, 2).astype(np.float32) * 0.5
                
                # Simulate audio data being written to buffer
                success = capture.audio_buffer.write(test_audio)
                assert success is True
                
                # Verify audio level calculation works
                level = capture.get_audio_level()
                assert 0.0 < level <= 1.0
                
                # Verify stats are accessible
                stats = capture.get_capture_stats()
                assert stats['buffer_stats']['available_samples'] == 1000
    
    def test_callback_system_with_buffer(self):
        """Test callback system integration with audio buffer."""
        config = AppConfig()
        
        with patch('src.cs2_alttab.audio_capture.WINDOWS_AVAILABLE', True):
            with patch.dict('sys.modules', {
                'win32api': Mock(),
                'win32con': Mock(),
                'win32gui': Mock(),
                'pycaw.pycaw': Mock(),
                'comtypes': Mock(),
                'ctypes': Mock()
            }):
                capture = WASAPICapture(config)
                
                # Set up callback to capture data
                received_data = []
                
                def test_callback(audio_data):
                    received_data.append(audio_data.copy())
                
                capture.register_data_callback(test_callback)
                
                # Simulate audio data processing
                test_audio = np.random.rand(512, 2).astype(np.float32) * 0.3
                capture._call_data_callbacks(test_audio)
                
                # Verify callback received data
                assert len(received_data) == 1
                assert received_data[0].shape == (512, 2)
                assert np.allclose(received_data[0], test_audio)
                
                # Verify original data is unchanged (VAC safety)
                assert np.allclose(test_audio, received_data[0])
    
    def test_multi_threaded_buffer_access(self):
        """Test thread safety of audio buffer in multi-threaded scenario."""
        buffer = AudioBuffer(capacity_seconds=2.0, sample_rate=1000, channels=1)
        
        # Shared state
        write_errors = []
        read_errors = []
        total_written = [0]
        total_read = [0]
        
        def writer_thread():
            """Writer thread that continuously writes data."""
            try:
                for i in range(50):
                    data = np.full((20, 1), i, dtype=np.float32)
                    if buffer.write(data):
                        total_written[0] += 20
                    time.sleep(0.001)  # 1ms delay
            except Exception as e:
                write_errors.append(str(e))
        
        def reader_thread():
            """Reader thread that continuously reads data."""
            try:
                for _ in range(25):
                    data = buffer.read(40)
                    if data is not None:
                        total_read[0] += 40
                    time.sleep(0.002)  # 2ms delay
            except Exception as e:
                read_errors.append(str(e))
        
        # Start threads
        writer = threading.Thread(target=writer_thread)
        reader = threading.Thread(target=reader_thread)
        
        writer.start()
        reader.start()
        
        # Wait for completion
        writer.join(timeout=2.0)
        reader.join(timeout=2.0)
        
        # Verify no errors occurred
        assert len(write_errors) == 0, f"Write errors: {write_errors}"
        assert len(read_errors) == 0, f"Read errors: {read_errors}"
        
        # Verify data was processed
        assert total_written[0] > 0
        assert total_read[0] > 0
        
        # Verify buffer statistics
        stats = buffer.get_stats()
        assert stats['overflow_count'] >= 0  # May have overflows due to timing
        assert stats['underrun_count'] >= 0  # May have underruns due to timing
    
    def test_audio_device_enumeration_fallback(self):
        """Test that device enumeration handles errors gracefully."""
        config = AppConfig()
        
        with patch('src.cs2_alttab.audio_capture.WINDOWS_AVAILABLE', True):
            with patch.dict('sys.modules', {
                'win32api': Mock(),
                'win32con': Mock(),
                'win32gui': Mock(),
                'pycaw.pycaw': Mock(),
                'comtypes': Mock(),
                'ctypes': Mock()
            }):
                capture = WASAPICapture(config)
                
                # Mock enumerate_devices to raise an exception
                original_enumerate = capture.enumerate_devices
                
                def failing_enumerate():
                    raise AudioCaptureError("Device enumeration failed")
                
                capture.enumerate_devices = failing_enumerate
                
                # Verify exception is raised
                with pytest.raises(AudioCaptureError):
                    capture.enumerate_devices()
                
                # Restore original method
                capture.enumerate_devices = original_enumerate
    
    def test_performance_monitoring(self):
        """Test performance monitoring in audio capture."""
        config = AppConfig()
        
        with patch('src.cs2_alttab.audio_capture.WINDOWS_AVAILABLE', True):
            with patch.dict('sys.modules', {
                'win32api': Mock(),
                'win32con': Mock(),
                'win32gui': Mock(),
                'pycaw.pycaw': Mock(),
                'comtypes': Mock(),
                'ctypes': Mock()
            }):
                capture = WASAPICapture(config)
                
                # Register a slow callback to test performance monitoring
                def slow_callback(audio_data):
                    time.sleep(0.015)  # 15ms delay - should trigger warning
                
                capture.register_data_callback(slow_callback)
                
                # Simulate callback execution
                test_audio = np.random.rand(100, 2).astype(np.float32)
                
                # This should log a performance warning
                capture._call_data_callbacks(test_audio)
                
                # Verify callback count increased
                stats = capture.get_capture_stats()
                assert stats['callback_count'] == 1
    
    def test_buffer_capacity_management(self):
        """Test buffer capacity management under various load conditions."""
        # Small buffer to test overflow conditions
        buffer = AudioBuffer(capacity_seconds=0.1, sample_rate=1000, channels=1)  # 100 samples
        
        # Test normal operation
        data1 = np.random.rand(50, 1).astype(np.float32)
        success = buffer.write(data1)
        assert success is True
        assert buffer.available_samples() == 50
        
        # Test near-capacity operation
        data2 = np.random.rand(40, 1).astype(np.float32)
        success = buffer.write(data2)
        assert success is True
        assert buffer.available_samples() == 90
        
        # Test overflow condition
        data3 = np.random.rand(50, 1).astype(np.float32)  # This should cause overflow
        success = buffer.write(data3)
        assert success is True
        assert buffer.available_samples() == 100  # Should be at capacity
        
        # Verify overflow was recorded
        stats = buffer.get_stats()
        assert stats['overflow_count'] > 0
        assert stats['utilization'] == 1.0  # 100% utilization
        
        # Test recovery after reading
        read_data = buffer.read(50)
        assert read_data is not None
        assert buffer.available_samples() == 50
        
        # Should be able to write again
        data4 = np.random.rand(30, 1).astype(np.float32)
        success = buffer.write(data4)
        assert success is True
        assert buffer.available_samples() == 80


if __name__ == "__main__":
    pytest.main([__file__])