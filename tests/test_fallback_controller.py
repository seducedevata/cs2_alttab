"""
Tests for fallback controller functionality.
"""

import pytest
import time
from unittest.mock import Mock, patch, MagicMock
import ctypes
from ctypes import wintypes

from src.cs2_alttab.fallback_controller import (
    FallbackController, FallbackMethod, FallbackResult
)
from src.cs2_alttab.window_manager import WindowInfo


class TestFallbackController:
    """Test cases for FallbackController."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.controller = FallbackController()
    
    def test_initialization(self):
        """Test controller initialization."""
        assert self.controller is not None
        assert len(self.controller._methods) == 3
        assert self.controller._method_test_results == {}
        assert self.controller._last_test_time == 0
    
    @patch('src.cs2_alttab.fallback_controller.user32')
    def test_set_foreground_window_method_success(self, mock_user32):
        """Test SetForegroundWindow method success."""
        # Mock successful SetForegroundWindow call
        mock_user32.SetForegroundWindow.return_value = True
        
        # Create test window info
        window_info = WindowInfo(
            hwnd=12345,
            title="Test Window",
            process_id=1000,
            process_name="test.exe",
            is_visible=True,
            is_foreground=False
        )
        
        # Test the method
        result = self.controller._set_foreground_window_method(window_info)
        
        assert result.method == FallbackMethod.SET_FOREGROUND_WINDOW
        assert result.success is True
        assert result.duration_ms >= 0
        assert result.error_message is None
        assert result.target_window == "Test Window"
        
        # Verify API was called correctly
        mock_user32.SetForegroundWindow.assert_called_once_with(12345)
    
    @patch('src.cs2_alttab.fallback_controller.user32')
    @patch('src.cs2_alttab.fallback_controller.kernel32')
    def test_set_foreground_window_method_failure(self, mock_kernel32, mock_user32):
        """Test SetForegroundWindow method failure."""
        # Mock failed SetForegroundWindow call
        mock_user32.SetForegroundWindow.return_value = False
        mock_kernel32.GetLastError.return_value = 5  # Access denied
        
        # Create test window info
        window_info = WindowInfo(
            hwnd=12345,
            title="Test Window",
            process_id=1000,
            process_name="test.exe",
            is_visible=True,
            is_foreground=False
        )
        
        # Test the method
        result = self.controller._set_foreground_window_method(window_info)
        
        assert result.method == FallbackMethod.SET_FOREGROUND_WINDOW
        assert result.success is False
        assert result.duration_ms >= 0
        assert "SetForegroundWindow failed" in result.error_message
        assert result.target_window == "Test Window"
    
    @patch('src.cs2_alttab.fallback_controller.user32')
    def test_show_window_set_active_method_success(self, mock_user32):
        """Test ShowWindow + SetActiveWindow method success."""
        # Mock successful calls
        mock_user32.ShowWindow.return_value = True
        mock_user32.SetActiveWindow.return_value = 12345  # Non-zero indicates success
        
        # Create test window info
        window_info = WindowInfo(
            hwnd=12345,
            title="Test Window",
            process_id=1000,
            process_name="test.exe",
            is_visible=True,
            is_foreground=False
        )
        
        # Test the method
        result = self.controller._show_window_set_active_method(window_info)
        
        assert result.method == FallbackMethod.SHOW_WINDOW_SET_ACTIVE
        assert result.success is True
        assert result.duration_ms >= 0
        assert result.error_message is None
        assert result.target_window == "Test Window"
        
        # Verify APIs were called correctly
        mock_user32.ShowWindow.assert_called_once()
        mock_user32.SetActiveWindow.assert_called_once_with(12345)
    
    @patch('src.cs2_alttab.fallback_controller.user32')
    def test_show_window_set_active_method_failure(self, mock_user32):
        """Test ShowWindow + SetActiveWindow method failure."""
        # Mock failed calls
        mock_user32.ShowWindow.return_value = False
        mock_user32.SetActiveWindow.return_value = 0  # Zero indicates failure
        
        # Create test window info
        window_info = WindowInfo(
            hwnd=12345,
            title="Test Window",
            process_id=1000,
            process_name="test.exe",
            is_visible=True,
            is_foreground=False
        )
        
        # Test the method
        result = self.controller._show_window_set_active_method(window_info)
        
        assert result.method == FallbackMethod.SHOW_WINDOW_SET_ACTIVE
        assert result.success is False
        assert result.duration_ms >= 0
        assert "ShowWindow: False" in result.error_message
        assert result.target_window == "Test Window"
    
    @patch('src.cs2_alttab.fallback_controller.user32')
    def test_post_message_method_success(self, mock_user32):
        """Test PostMessage method success."""
        # Mock successful calls
        mock_user32.GetForegroundWindow.return_value = 54321
        mock_user32.PostMessageW.return_value = True
        
        # Create test window info
        window_info = WindowInfo(
            hwnd=12345,
            title="Test Window",
            process_id=1000,
            process_name="test.exe",
            is_visible=True,
            is_foreground=False
        )
        
        # Test the method
        result = self.controller._post_message_method(window_info)
        
        assert result.method == FallbackMethod.POST_MESSAGE_KEYDOWN
        assert result.success is True
        assert result.duration_ms >= 0
        assert result.error_message is None
        assert result.target_window == "Test Window"
        
        # Verify PostMessage was called 4 times (Alt down, Tab down, Tab up, Alt up)
        assert mock_user32.PostMessageW.call_count == 4
    
    @patch('src.cs2_alttab.fallback_controller.user32')
    def test_post_message_method_no_foreground_window(self, mock_user32):
        """Test PostMessage method when no foreground window."""
        # Mock no foreground window
        mock_user32.GetForegroundWindow.return_value = 0
        
        # Create test window info
        window_info = WindowInfo(
            hwnd=12345,
            title="Test Window",
            process_id=1000,
            process_name="test.exe",
            is_visible=True,
            is_foreground=False
        )
        
        # Test the method
        result = self.controller._post_message_method(window_info)
        
        assert result.method == FallbackMethod.POST_MESSAGE_KEYDOWN
        assert result.success is False
        assert result.duration_ms == 0.0
        assert "No foreground window found" in result.error_message
    
    @patch('src.cs2_alttab.fallback_controller.user32')
    def test_trigger_fallback_success(self, mock_user32):
        """Test successful fallback trigger."""
        # Mock Windows API calls for successful SetForegroundWindow
        mock_user32.SetForegroundWindow.return_value = True
        
        # Mock finding a target window
        target_window = WindowInfo(
            hwnd=12345,
            title="Target Window",
            process_id=1000,
            process_name="target.exe",
            is_visible=True,
            is_foreground=False
        )
        
        with patch.object(self.controller, '_find_next_window', return_value=target_window):
            # Test trigger
            result = self.controller.trigger_fallback()
            
            assert result.success is True
            assert result.method == FallbackMethod.SET_FOREGROUND_WINDOW
            assert result.target_window == "Target Window"
            
            # Verify SetForegroundWindow was called
            mock_user32.SetForegroundWindow.assert_called_with(12345)
    
    def test_trigger_fallback_no_target_window(self):
        """Test fallback trigger when no target window found."""
        with patch.object(self.controller, '_find_next_window', return_value=None):
            # Test trigger
            result = self.controller.trigger_fallback()
            
            assert result.success is False
            assert "No suitable target window found" in result.error_message
    
    @patch('src.cs2_alttab.fallback_controller.user32')
    @patch('src.cs2_alttab.fallback_controller.kernel32')
    def test_trigger_fallback_all_methods_fail(self, mock_kernel32, mock_user32):
        """Test fallback trigger when all methods fail."""
        # Mock all Windows API calls to fail
        mock_user32.SetForegroundWindow.return_value = False
        mock_user32.ShowWindow.return_value = False
        mock_user32.SetActiveWindow.return_value = 0
        mock_user32.GetForegroundWindow.return_value = 0  # No foreground window for PostMessage
        mock_kernel32.GetLastError.return_value = 5  # Access denied
        
        # Mock finding a target window
        target_window = WindowInfo(
            hwnd=12345,
            title="Target Window",
            process_id=1000,
            process_name="target.exe",
            is_visible=True,
            is_foreground=False
        )
        
        with patch.object(self.controller, '_find_next_window', return_value=target_window):
            # Test trigger
            result = self.controller.trigger_fallback()
            
            assert result.success is False
            assert "All fallback methods failed" in result.error_message
    
    @patch('src.cs2_alttab.fallback_controller.user32')
    def test_trigger_fallback_preferred_method(self, mock_user32):
        """Test fallback trigger with preferred method."""
        # Mock Windows API calls for successful ShowWindow + SetActiveWindow
        mock_user32.ShowWindow.return_value = True
        mock_user32.SetActiveWindow.return_value = 12345  # Non-zero indicates success
        
        # Mock finding a target window
        target_window = WindowInfo(
            hwnd=12345,
            title="Target Window",
            process_id=1000,
            process_name="target.exe",
            is_visible=True,
            is_foreground=False
        )
        
        with patch.object(self.controller, '_find_next_window', return_value=target_window):
            # Test trigger with preferred method
            result = self.controller.trigger_fallback(FallbackMethod.SHOW_WINDOW_SET_ACTIVE)
            
            assert result.success is True
            assert result.method == FallbackMethod.SHOW_WINDOW_SET_ACTIVE
            
            # Verify ShowWindow and SetActiveWindow were called
            mock_user32.ShowWindow.assert_called()
            mock_user32.SetActiveWindow.assert_called_with(12345)
    
    @patch('src.cs2_alttab.fallback_controller.user32')
    @patch.object(FallbackController, '_find_test_target_window')
    def test_test_fallback_methods(self, mock_find_test, mock_user32):
        """Test fallback method testing."""
        # Mock finding test target
        test_window = WindowInfo(
            hwnd=99999,
            title="Test Target",
            process_id=2000,
            process_name="notepad.exe",
            is_visible=True,
            is_foreground=False
        )
        mock_find_test.return_value = test_window
        
        # Mock original foreground window
        mock_user32.GetForegroundWindow.return_value = 11111
        mock_user32.SetForegroundWindow.return_value = True
        mock_user32.ShowWindow.return_value = True
        mock_user32.SetActiveWindow.return_value = 99999
        mock_user32.PostMessageW.return_value = True
        
        # Test methods
        results = self.controller.test_fallback_methods()
        
        assert len(results) == 3
        assert FallbackMethod.SET_FOREGROUND_WINDOW in results
        assert FallbackMethod.SHOW_WINDOW_SET_ACTIVE in results
        assert FallbackMethod.POST_MESSAGE_KEYDOWN in results
        
        # Results should be cached
        assert self.controller._method_test_results == results
        assert self.controller._last_test_time > 0
    
    def test_get_best_method(self):
        """Test getting best available method."""
        # Mock test results
        self.controller._method_test_results = {
            FallbackMethod.SET_FOREGROUND_WINDOW: False,
            FallbackMethod.SHOW_WINDOW_SET_ACTIVE: True,
            FallbackMethod.POST_MESSAGE_KEYDOWN: False
        }
        self.controller._last_test_time = time.time()
        
        best_method = self.controller.get_best_method()
        
        assert best_method == FallbackMethod.SHOW_WINDOW_SET_ACTIVE
    
    def test_get_best_method_none_working(self):
        """Test getting best method when none work."""
        # Mock test results with all failing
        self.controller._method_test_results = {
            FallbackMethod.SET_FOREGROUND_WINDOW: False,
            FallbackMethod.SHOW_WINDOW_SET_ACTIVE: False,
            FallbackMethod.POST_MESSAGE_KEYDOWN: False
        }
        self.controller._last_test_time = time.time()
        
        best_method = self.controller.get_best_method()
        
        assert best_method is None
    
    def test_get_method_status(self):
        """Test getting method status information."""
        # Mock test results
        self.controller._method_test_results = {
            FallbackMethod.SET_FOREGROUND_WINDOW: True,
            FallbackMethod.SHOW_WINDOW_SET_ACTIVE: False,
            FallbackMethod.POST_MESSAGE_KEYDOWN: True
        }
        self.controller._last_test_time = time.time()
        
        status = self.controller.get_method_status()
        
        assert 'available_methods' in status
        assert 'test_results' in status
        assert 'best_method' in status
        assert 'working_methods' in status
        assert 'last_test_time' in status
        assert 'cache_valid' in status
        
        assert len(status['available_methods']) == 3
        assert len(status['working_methods']) == 2
        assert status['best_method'] == FallbackMethod.SET_FOREGROUND_WINDOW.value
    
    @patch('src.cs2_alttab.fallback_controller.user32')
    def test_find_next_window(self, mock_user32):
        """Test finding next suitable window."""
        # Mock current foreground window
        mock_user32.GetForegroundWindow.return_value = 12345
        
        # Mock GetWindow to return next window
        mock_user32.GetWindow.return_value = 54321
        
        # Mock window manager methods
        with patch.object(self.controller.window_manager, '_get_window_info') as mock_get_info:
            with patch.object(self.controller.window_manager, '_is_cs2_window') as mock_is_cs2:
                # Mock window info for next window
                next_window = WindowInfo(
                    hwnd=54321,
                    title="Next Window",
                    process_id=3000,
                    process_name="other.exe",
                    is_visible=True,
                    is_foreground=False
                )
                mock_get_info.return_value = next_window
                mock_is_cs2.return_value = False
                
                # Test finding next window
                result = self.controller._find_next_window()
                
                assert result is not None
                assert result.hwnd == 54321
                assert result.title == "Next Window"
                
                mock_user32.GetForegroundWindow.assert_called_once()
                mock_user32.GetWindow.assert_called_once()
    
    @patch('src.cs2_alttab.fallback_controller.user32')
    def test_find_test_target_window(self, mock_user32):
        """Test finding test target window."""
        # Mock EnumWindows callback
        def mock_enum_windows(callback, lparam):
            # Simulate calling callback with test windows
            callback(11111, lparam)  # Explorer window
            callback(22222, lparam)  # Notepad window
            return True
        
        mock_user32.EnumWindows.side_effect = mock_enum_windows
        
        # Mock window manager methods
        with patch.object(self.controller.window_manager, '_get_window_info') as mock_get_info:
            with patch.object(self.controller.window_manager, '_is_cs2_window') as mock_is_cs2:
                # Mock window info
                def mock_get_info_side_effect(hwnd):
                    if hwnd == 11111:
                        return WindowInfo(
                            hwnd=11111,
                            title="File Explorer",
                            process_id=4000,
                            process_name="explorer.exe",
                            is_visible=True,
                            is_foreground=False
                        )
                    elif hwnd == 22222:
                        return WindowInfo(
                            hwnd=22222,
                            title="Notepad",
                            process_id=5000,
                            process_name="notepad.exe",
                            is_visible=True,
                            is_foreground=False
                        )
                    return None
                
                mock_get_info.side_effect = mock_get_info_side_effect
                mock_is_cs2.return_value = False
                
                # Test finding test target
                result = self.controller._find_test_target_window()
                
                assert result is not None
                assert result.process_name == "explorer.exe"  # Should prefer explorer
                assert result.title == "File Explorer"


class TestFallbackResult:
    """Test cases for FallbackResult dataclass."""
    
    def test_fallback_result_creation(self):
        """Test creating FallbackResult."""
        result = FallbackResult(
            method=FallbackMethod.SET_FOREGROUND_WINDOW,
            success=True,
            duration_ms=25.5,
            error_message=None,
            target_window="Test Window"
        )
        
        assert result.method == FallbackMethod.SET_FOREGROUND_WINDOW
        assert result.success is True
        assert result.duration_ms == 25.5
        assert result.error_message is None
        assert result.target_window == "Test Window"
    
    def test_fallback_result_with_error(self):
        """Test creating FallbackResult with error."""
        result = FallbackResult(
            method=FallbackMethod.POST_MESSAGE_KEYDOWN,
            success=False,
            duration_ms=10.0,
            error_message="PostMessage failed",
            target_window="Failed Window"
        )
        
        assert result.method == FallbackMethod.POST_MESSAGE_KEYDOWN
        assert result.success is False
        assert result.duration_ms == 10.0
        assert result.error_message == "PostMessage failed"
        assert result.target_window == "Failed Window"


if __name__ == '__main__':
    pytest.main([__file__])