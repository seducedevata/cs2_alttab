"""
Unit tests for WindowManager class.

Tests window detection and CS2 process monitoring with mocked Windows API calls.
"""

import unittest
from unittest.mock import Mock, patch, MagicMock
import ctypes
from ctypes import wintypes
import time

from src.cs2_alttab.window_manager import WindowManager, WindowInfo


class TestWindowManager(unittest.TestCase):
    """Test cases for WindowManager class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.window_manager = WindowManager()
    
    @patch('src.cs2_alttab.window_manager.user32')
    def test_is_cs2_active_with_cs2_foreground(self, mock_user32):
        """Test is_cs2_active returns True when CS2 is the foreground window."""
        # Mock foreground window
        mock_hwnd = 12345
        mock_user32.GetForegroundWindow.return_value = mock_hwnd
        
        # Mock window info directly
        mock_window_info = WindowInfo(
            hwnd=mock_hwnd,
            title="Counter-Strike 2",
            process_id=1234,
            process_name="cs2.exe",
            is_visible=True,
            is_foreground=True
        )
        
        with patch.object(self.window_manager, '_get_window_info', return_value=mock_window_info):
            result = self.window_manager.is_cs2_active()
        
        self.assertTrue(result)
        mock_user32.GetForegroundWindow.assert_called_once()
    
    @patch('src.cs2_alttab.window_manager.user32')
    def test_is_cs2_active_with_non_cs2_foreground(self, mock_user32):
        """Test is_cs2_active returns False when non-CS2 window is foreground."""
        # Mock foreground window
        mock_hwnd = 12345
        mock_user32.GetForegroundWindow.return_value = mock_hwnd
        
        # Mock window info directly
        mock_window_info = WindowInfo(
            hwnd=mock_hwnd,
            title="Notepad",
            process_id=5678,
            process_name="notepad.exe",
            is_visible=True,
            is_foreground=True
        )
        
        with patch.object(self.window_manager, '_get_window_info', return_value=mock_window_info):
            result = self.window_manager.is_cs2_active()
        
        self.assertFalse(result)
    
    @patch('src.cs2_alttab.window_manager.user32')
    def test_is_cs2_active_no_foreground_window(self, mock_user32):
        """Test is_cs2_active returns False when no foreground window."""
        mock_user32.GetForegroundWindow.return_value = 0  # No foreground window
        
        result = self.window_manager.is_cs2_active()
        
        self.assertFalse(result)
    
    @patch('src.cs2_alttab.window_manager.user32')
    def test_is_cs2_active_caching(self, mock_user32):
        """Test that is_cs2_active uses caching to avoid excessive API calls."""
        # Mock foreground window
        mock_hwnd = 12345
        mock_user32.GetForegroundWindow.return_value = mock_hwnd
        
        # Mock window info directly
        mock_window_info = WindowInfo(
            hwnd=mock_hwnd,
            title="Counter-Strike 2",
            process_id=1234,
            process_name="cs2.exe",
            is_visible=True,
            is_foreground=True
        )
        
        with patch.object(self.window_manager, '_get_window_info', return_value=mock_window_info):
            # First call
            result1 = self.window_manager.is_cs2_active()
            # Second call immediately after (should use cache)
            result2 = self.window_manager.is_cs2_active()
        
        self.assertTrue(result1)
        self.assertTrue(result2)
        # Should only call GetForegroundWindow once due to caching
        self.assertEqual(mock_user32.GetForegroundWindow.call_count, 1)
    
    @patch('src.cs2_alttab.window_manager.user32')
    def test_find_cs2_windows(self, mock_user32):
        """Test finding CS2 windows through enumeration."""
        # Mock window enumeration
        mock_windows = [
            (11111, "Counter-Strike 2", 1001, "cs2.exe", True),
            (22222, "Notepad", 1002, "notepad.exe", True),
            (33333, "CS2", 1003, "cs2.exe", True),
        ]
        
        def mock_enum_windows(callback, lparam):
            for hwnd, title, pid, process_name, visible in mock_windows:
                callback(hwnd, lparam)
            return True
        
        mock_user32.EnumWindows.side_effect = mock_enum_windows
        
        # Mock window info retrieval
        def mock_get_window_info(hwnd):
            for mock_hwnd, title, pid, process_name, visible in mock_windows:
                if hwnd == mock_hwnd:
                    return WindowInfo(
                        hwnd=hwnd,
                        title=title,
                        process_id=pid,
                        process_name=process_name,
                        is_visible=visible,
                        is_foreground=False
                    )
            return None
        
        with patch.object(self.window_manager, '_get_window_info', side_effect=mock_get_window_info):
            cs2_windows = self.window_manager.find_cs2_windows()
        
        self.assertEqual(len(cs2_windows), 2)  # Should find 2 CS2 windows
        self.assertEqual(cs2_windows[0].title, "Counter-Strike 2")
        self.assertEqual(cs2_windows[1].title, "CS2")
    
    @patch('src.cs2_alttab.window_manager.kernel32')
    @patch('src.cs2_alttab.window_manager.psapi')
    def test_get_process_name(self, mock_psapi, mock_kernel32):
        """Test getting process name from process ID."""
        mock_process_id = 1234
        mock_handle = 9999
        
        # Mock process opening
        mock_kernel32.OpenProcess.return_value = mock_handle
        
        # Mock process name retrieval
        def mock_get_module_name(handle, module, buffer, size):
            test_name = "cs2.exe"
            for i, char in enumerate(test_name):
                buffer[i] = char
            return len(test_name)
        
        mock_psapi.GetModuleBaseNameW.side_effect = mock_get_module_name
        
        result = self.window_manager._get_process_name(mock_process_id)
        
        self.assertEqual(result, "cs2.exe")
        mock_kernel32.OpenProcess.assert_called_once()
        mock_kernel32.CloseHandle.assert_called_once_with(mock_handle)
    
    @patch('src.cs2_alttab.window_manager.kernel32')
    def test_get_process_name_access_denied(self, mock_kernel32):
        """Test getting process name when access is denied."""
        mock_process_id = 1234
        
        # Mock process opening failure
        mock_kernel32.OpenProcess.return_value = 0  # NULL handle indicates failure
        
        result = self.window_manager._get_process_name(mock_process_id)
        
        self.assertEqual(result, "")
    
    def test_is_cs2_window_by_process_name(self):
        """Test CS2 window detection by process name."""
        window_info = WindowInfo(
            hwnd=12345,
            title="Some Window",
            process_id=1234,
            process_name="cs2.exe",
            is_visible=True,
            is_foreground=False
        )
        
        result = self.window_manager._is_cs2_window(window_info)
        
        self.assertTrue(result)
    
    def test_is_cs2_window_by_title(self):
        """Test CS2 window detection by window title."""
        window_info = WindowInfo(
            hwnd=12345,
            title="Counter-Strike 2",
            process_id=1234,
            process_name="unknown.exe",
            is_visible=True,
            is_foreground=False
        )
        
        result = self.window_manager._is_cs2_window(window_info)
        
        self.assertTrue(result)
    
    def test_is_cs2_window_invisible_window(self):
        """Test that invisible windows are not considered CS2 windows."""
        window_info = WindowInfo(
            hwnd=12345,
            title="Counter-Strike 2",
            process_id=1234,
            process_name="cs2.exe",
            is_visible=False,  # Not visible
            is_foreground=False
        )
        
        result = self.window_manager._is_cs2_window(window_info)
        
        self.assertFalse(result)
    
    def test_is_cs2_window_non_cs2(self):
        """Test that non-CS2 windows are correctly identified."""
        window_info = WindowInfo(
            hwnd=12345,
            title="Notepad",
            process_id=1234,
            process_name="notepad.exe",
            is_visible=True,
            is_foreground=False
        )
        
        result = self.window_manager._is_cs2_window(window_info)
        
        self.assertFalse(result)
    
    @patch('src.cs2_alttab.window_manager.user32')
    def test_get_active_window_info(self, mock_user32):
        """Test getting active window information."""
        mock_hwnd = 12345
        mock_user32.GetForegroundWindow.return_value = mock_hwnd
        
        mock_window_info = WindowInfo(
            hwnd=mock_hwnd,
            title="Test Window",
            process_id=1234,
            process_name="test.exe",
            is_visible=True,
            is_foreground=True
        )
        
        with patch.object(self.window_manager, '_get_window_info', return_value=mock_window_info):
            result = self.window_manager.get_active_window_info()
        
        self.assertIsNotNone(result)
        self.assertEqual(result.title, "Test Window")
        self.assertTrue(result.is_foreground)
    
    def test_monitor_cs2_state(self):
        """Test comprehensive CS2 state monitoring."""
        mock_cs2_window = WindowInfo(
            hwnd=12345,
            title="Counter-Strike 2",
            process_id=1234,
            process_name="cs2.exe",
            is_visible=True,
            is_foreground=True
        )
        
        with patch.object(self.window_manager, 'is_cs2_active', return_value=True), \
             patch.object(self.window_manager, 'get_cs2_window_info', return_value=mock_cs2_window), \
             patch.object(self.window_manager, 'get_active_window_info', return_value=mock_cs2_window):
            
            state = self.window_manager.monitor_cs2_state()
        
        self.assertTrue(state['cs2_is_active'])
        self.assertIsNotNone(state['cs2_window'])
        self.assertEqual(state['cs2_window']['title'], "Counter-Strike 2")
        self.assertEqual(state['cs2_window']['process_name'], "cs2.exe")
        self.assertIsNotNone(state['active_window'])
        self.assertIn('timestamp', state)
    
    def test_monitor_cs2_state_no_cs2(self):
        """Test CS2 state monitoring when CS2 is not running."""
        with patch.object(self.window_manager, 'is_cs2_active', return_value=False), \
             patch.object(self.window_manager, 'get_cs2_window_info', return_value=None), \
             patch.object(self.window_manager, 'get_active_window_info', return_value=None):
            
            state = self.window_manager.monitor_cs2_state()
        
        self.assertFalse(state['cs2_is_active'])
        self.assertIsNone(state['cs2_window'])
        self.assertIsNone(state['active_window'])
        self.assertIn('timestamp', state)
    
    @patch('src.cs2_alttab.window_manager.user32')
    def test_error_handling_in_is_cs2_active(self, mock_user32):
        """Test error handling in is_cs2_active method."""
        # Mock an exception in GetForegroundWindow
        mock_user32.GetForegroundWindow.side_effect = Exception("Windows API error")
        
        result = self.window_manager.is_cs2_active()
        
        self.assertFalse(result)  # Should return False on error
    
    def test_cache_expiration(self):
        """Test that cache expires after the check interval."""
        # Set a very short check interval for testing
        self.window_manager._check_interval = 0.01  # 10ms
        
        with patch.object(self.window_manager, '_get_window_info') as mock_get_info:
            mock_get_info.return_value = WindowInfo(
                hwnd=12345,
                title="Counter-Strike 2",
                process_id=1234,
                process_name="cs2.exe",
                is_visible=True,
                is_foreground=True
            )
            
            with patch('src.cs2_alttab.window_manager.user32') as mock_user32:
                mock_user32.GetForegroundWindow.return_value = 12345
                
                # First call
                result1 = self.window_manager.is_cs2_active()
                
                # Wait for cache to expire
                time.sleep(0.02)
                
                # Second call after cache expiration
                result2 = self.window_manager.is_cs2_active()
        
        self.assertTrue(result1)
        self.assertTrue(result2)
        # Should call GetForegroundWindow twice due to cache expiration
        self.assertEqual(mock_user32.GetForegroundWindow.call_count, 2)
    
    def _mock_get_window_text(self, text):
        """Helper method to mock GetWindowTextW."""
        def mock_func(hwnd, buffer, length):
            # Copy the text to the buffer
            text_to_copy = text[:length-1] if len(text) >= length else text
            for i, char in enumerate(text_to_copy):
                buffer[i] = char
            # Null terminate
            if len(text_to_copy) < length:
                buffer[len(text_to_copy)] = '\0'
            return len(text_to_copy)
        return mock_func


if __name__ == '__main__':
    unittest.main()