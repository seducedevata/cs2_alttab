"""
Fallback trigger methods for fullscreen compatibility.

This module provides alternative window switching methods when the primary
SendInput Alt+Tab method fails in fullscreen exclusive mode or due to
security restrictions.
"""

import ctypes
from ctypes import wintypes
import logging
import time
from typing import Optional, Dict, List, Callable, Any
from dataclasses import dataclass
from enum import Enum

from .window_manager import WindowManager, WindowInfo

# Windows API constants
SW_RESTORE = 9
SW_SHOW = 5
SW_SHOWNOACTIVATE = 4

WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_SYSKEYDOWN = 0x0104
WM_SYSKEYUP = 0x0105

VK_MENU = 0x12      # Alt key
VK_TAB = 0x09       # Tab key

# Windows API function definitions
user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32

# Function prototypes
user32.SetForegroundWindow.argtypes = [wintypes.HWND]
user32.SetForegroundWindow.restype = wintypes.BOOL
user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
user32.ShowWindow.restype = wintypes.BOOL
user32.SetActiveWindow.argtypes = [wintypes.HWND]
user32.SetActiveWindow.restype = wintypes.HWND
user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
user32.PostMessageW.restype = wintypes.BOOL
user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
user32.GetWindow.restype = wintypes.HWND

# Constants for GetWindow
GW_HWNDNEXT = 2


class FallbackMethod(Enum):
    """Available fallback trigger methods."""
    SET_FOREGROUND_WINDOW = "set_foreground_window"
    SHOW_WINDOW_SET_ACTIVE = "show_window_set_active"
    POST_MESSAGE_KEYDOWN = "post_message_keydown"


@dataclass
class FallbackResult:
    """Result of a fallback trigger attempt."""
    method: FallbackMethod
    success: bool
    duration_ms: float
    error_message: Optional[str] = None
    target_window: Optional[str] = None


class FallbackController:
    """
    Provides alternative window switching methods for fullscreen compatibility.
    
    When the primary SendInput Alt+Tab method fails (common in fullscreen
    exclusive mode), this controller provides several fallback methods.
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.window_manager = WindowManager()
        
        # Method registry with priority order (highest priority first)
        self._methods = [
            (FallbackMethod.SET_FOREGROUND_WINDOW, self._set_foreground_window_method),
            (FallbackMethod.SHOW_WINDOW_SET_ACTIVE, self._show_window_set_active_method),
            (FallbackMethod.POST_MESSAGE_KEYDOWN, self._post_message_method),
        ]
        
        # Cache for method testing results
        self._method_test_results: Dict[FallbackMethod, bool] = {}
        self._last_test_time = 0
        self._test_cache_duration = 30.0  # Cache test results for 30 seconds
    
    def trigger_fallback(self, preferred_method: Optional[FallbackMethod] = None) -> FallbackResult:
        """
        Attempt to trigger window switching using fallback methods.
        
        Args:
            preferred_method: Specific method to try first, or None for auto-selection
            
        Returns:
            FallbackResult: Result of the fallback attempt
        """
        # Get the next window to switch to
        target_window = self._find_next_window()
        if not target_window:
            return FallbackResult(
                method=FallbackMethod.SET_FOREGROUND_WINDOW,
                success=False,
                duration_ms=0.0,
                error_message="No suitable target window found"
            )
        
        # Try preferred method first if specified
        if preferred_method:
            method_func = self._get_method_function(preferred_method)
            if method_func:
                result = method_func(target_window)
                if result.success:
                    return result
                self.logger.debug(f"Preferred method {preferred_method.value} failed: {result.error_message}")
        
        # Try methods in priority order
        for method, method_func in self._methods:
            if preferred_method and method == preferred_method:
                continue  # Already tried above
            
            try:
                result = method_func(target_window)
                if result.success:
                    self.logger.info(f"Fallback method {method.value} succeeded")
                    return result
                else:
                    self.logger.debug(f"Fallback method {method.value} failed: {result.error_message}")
            except Exception as e:
                self.logger.error(f"Error in fallback method {method.value}: {e}")
        
        # All methods failed
        return FallbackResult(
            method=FallbackMethod.SET_FOREGROUND_WINDOW,
            success=False,
            duration_ms=0.0,
            error_message="All fallback methods failed",
            target_window=target_window.title if target_window else None
        )
    
    def test_fallback_methods(self) -> Dict[FallbackMethod, bool]:
        """
        Test all fallback methods to determine which ones work.
        
        Returns:
            Dict[FallbackMethod, bool]: Dictionary mapping methods to success status
        """
        current_time = time.time()
        
        # Return cached results if still valid
        if (current_time - self._last_test_time < self._test_cache_duration and 
            self._method_test_results):
            return self._method_test_results.copy()
        
        self.logger.info("Testing fallback methods...")
        results = {}
        
        # Get current foreground window to restore later
        original_window = user32.GetForegroundWindow()
        
        for method, method_func in self._methods:
            try:
                # Find a test target window (not CS2)
                test_target = self._find_test_target_window()
                if not test_target:
                    results[method] = False
                    continue
                
                # Test the method
                result = method_func(test_target)
                results[method] = result.success
                
                # Small delay between tests
                time.sleep(0.1)
                
                # Restore original window
                if original_window:
                    user32.SetForegroundWindow(original_window)
                
            except Exception as e:
                self.logger.error(f"Error testing method {method.value}: {e}")
                results[method] = False
        
        # Cache results
        self._method_test_results = results
        self._last_test_time = current_time
        
        working_methods = [method.value for method, works in results.items() if works]
        self.logger.info(f"Working fallback methods: {working_methods}")
        
        return results
    
    def get_best_method(self) -> Optional[FallbackMethod]:
        """
        Get the best available fallback method based on testing.
        
        Returns:
            Optional[FallbackMethod]: Best method or None if none work
        """
        test_results = self.test_fallback_methods()
        
        # Return first working method in priority order
        for method, _ in self._methods:
            if test_results.get(method, False):
                return method
        
        return None
    
    def _set_foreground_window_method(self, target_window: WindowInfo) -> FallbackResult:
        """
        Fallback method using SetForegroundWindow API.
        
        Args:
            target_window: Window to switch to
            
        Returns:
            FallbackResult: Result of the attempt
        """
        start_time = time.time()
        
        try:
            success = bool(user32.SetForegroundWindow(target_window.hwnd))
            
            end_time = time.time()
            duration_ms = (end_time - start_time) * 1000
            
            if success:
                self.logger.debug(f"SetForegroundWindow succeeded for {target_window.title}")
            else:
                error_code = kernel32.GetLastError()
                error_msg = f"SetForegroundWindow failed (error: {error_code})"
                self.logger.debug(error_msg)
            
            return FallbackResult(
                method=FallbackMethod.SET_FOREGROUND_WINDOW,
                success=success,
                duration_ms=duration_ms,
                error_message=None if success else f"SetForegroundWindow failed (error: {kernel32.GetLastError()})",
                target_window=target_window.title
            )
            
        except Exception as e:
            end_time = time.time()
            duration_ms = (end_time - start_time) * 1000
            
            return FallbackResult(
                method=FallbackMethod.SET_FOREGROUND_WINDOW,
                success=False,
                duration_ms=duration_ms,
                error_message=str(e),
                target_window=target_window.title
            )
    
    def _show_window_set_active_method(self, target_window: WindowInfo) -> FallbackResult:
        """
        Fallback method using ShowWindow + SetActiveWindow combination.
        
        Args:
            target_window: Window to switch to
            
        Returns:
            FallbackResult: Result of the attempt
        """
        start_time = time.time()
        
        try:
            # First show the window
            show_result = bool(user32.ShowWindow(target_window.hwnd, SW_RESTORE))
            if not show_result:
                # Try with SW_SHOW if SW_RESTORE fails
                show_result = bool(user32.ShowWindow(target_window.hwnd, SW_SHOW))
            
            # Then set it as active
            active_result = user32.SetActiveWindow(target_window.hwnd)
            
            end_time = time.time()
            duration_ms = (end_time - start_time) * 1000
            
            success = show_result and (active_result != 0)
            
            if success:
                self.logger.debug(f"ShowWindow+SetActiveWindow succeeded for {target_window.title}")
            else:
                error_msg = f"ShowWindow: {show_result}, SetActiveWindow: {active_result != 0}"
                self.logger.debug(f"ShowWindow+SetActiveWindow failed: {error_msg}")
            
            return FallbackResult(
                method=FallbackMethod.SHOW_WINDOW_SET_ACTIVE,
                success=success,
                duration_ms=duration_ms,
                error_message=None if success else f"ShowWindow: {show_result}, SetActiveWindow: {active_result != 0}",
                target_window=target_window.title
            )
            
        except Exception as e:
            end_time = time.time()
            duration_ms = (end_time - start_time) * 1000
            
            return FallbackResult(
                method=FallbackMethod.SHOW_WINDOW_SET_ACTIVE,
                success=False,
                duration_ms=duration_ms,
                error_message=str(e),
                target_window=target_window.title
            )
    
    def _post_message_method(self, target_window: WindowInfo) -> FallbackResult:
        """
        Fallback method using PostMessage with WM_KEYDOWN/WM_KEYUP for Alt+Tab.
        
        Args:
            target_window: Window to switch to (not used directly, sends to current window)
            
        Returns:
            FallbackResult: Result of the attempt
        """
        start_time = time.time()
        
        try:
            # Get current foreground window to send messages to
            current_window = user32.GetForegroundWindow()
            if not current_window:
                return FallbackResult(
                    method=FallbackMethod.POST_MESSAGE_KEYDOWN,
                    success=False,
                    duration_ms=0.0,
                    error_message="No foreground window found"
                )
            
            # Send Alt+Tab key sequence via PostMessage
            # Alt key down (system key)
            alt_down = bool(user32.PostMessageW(current_window, WM_SYSKEYDOWN, VK_MENU, 0))
            
            # Tab key down while Alt is held
            tab_down = bool(user32.PostMessageW(current_window, WM_KEYDOWN, VK_TAB, 0))
            
            # Tab key up
            tab_up = bool(user32.PostMessageW(current_window, WM_KEYUP, VK_TAB, 0))
            
            # Alt key up (system key)
            alt_up = bool(user32.PostMessageW(current_window, WM_SYSKEYUP, VK_MENU, 0))
            
            end_time = time.time()
            duration_ms = (end_time - start_time) * 1000
            
            success = alt_down and tab_down and tab_up and alt_up
            
            if success:
                self.logger.debug("PostMessage Alt+Tab sequence sent successfully")
            else:
                error_msg = f"PostMessage results: Alt↓:{alt_down}, Tab↓:{tab_down}, Tab↑:{tab_up}, Alt↑:{alt_up}"
                self.logger.debug(f"PostMessage Alt+Tab failed: {error_msg}")
            
            return FallbackResult(
                method=FallbackMethod.POST_MESSAGE_KEYDOWN,
                success=success,
                duration_ms=duration_ms,
                error_message=None if success else f"PostMessage sequence failed",
                target_window=target_window.title
            )
            
        except Exception as e:
            end_time = time.time()
            duration_ms = (end_time - start_time) * 1000
            
            return FallbackResult(
                method=FallbackMethod.POST_MESSAGE_KEYDOWN,
                success=False,
                duration_ms=duration_ms,
                error_message=str(e),
                target_window=target_window.title
            )
    
    def _find_next_window(self) -> Optional[WindowInfo]:
        """
        Find the next suitable window to switch to (not CS2).
        
        Returns:
            Optional[WindowInfo]: Next window or None if not found
        """
        try:
            # Get current foreground window
            current_hwnd = user32.GetForegroundWindow()
            if not current_hwnd:
                return None
            
            # Find next visible window that's not CS2
            next_hwnd = current_hwnd
            for _ in range(20):  # Limit search to prevent infinite loop
                next_hwnd = user32.GetWindow(next_hwnd, GW_HWNDNEXT)
                if not next_hwnd:
                    break
                
                window_info = self.window_manager._get_window_info(next_hwnd)
                if (window_info and 
                    window_info.is_visible and 
                    window_info.title.strip() and  # Has a title
                    not self.window_manager._is_cs2_window(window_info)):
                    return window_info
            
            # If no next window found, try to find any suitable window
            all_windows = []
            
            def enum_callback(hwnd, lparam):
                window_info = self.window_manager._get_window_info(hwnd)
                if (window_info and 
                    window_info.is_visible and 
                    window_info.title.strip() and
                    not self.window_manager._is_cs2_window(window_info)):
                    all_windows.append(window_info)
                return True
            
            callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
            callback = callback_type(enum_callback)
            user32.EnumWindows(callback, 0)
            
            # Return first suitable window
            return all_windows[0] if all_windows else None
            
        except Exception as e:
            self.logger.error(f"Error finding next window: {e}")
            return None
    
    def _find_test_target_window(self) -> Optional[WindowInfo]:
        """
        Find a window suitable for testing (not CS2, preferably Explorer or similar).
        
        Returns:
            Optional[WindowInfo]: Test target window or None if not found
        """
        try:
            preferred_targets = ['explorer.exe', 'notepad.exe', 'calc.exe']
            all_windows = []
            
            def enum_callback(hwnd, lparam):
                window_info = self.window_manager._get_window_info(hwnd)
                if (window_info and 
                    window_info.is_visible and 
                    window_info.title.strip() and
                    not self.window_manager._is_cs2_window(window_info)):
                    all_windows.append(window_info)
                return True
            
            callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
            callback = callback_type(enum_callback)
            user32.EnumWindows(callback, 0)
            
            # Try to find preferred targets first
            for target in preferred_targets:
                for window in all_windows:
                    if target in window.process_name.lower():
                        return window
            
            # Return any suitable window
            return all_windows[0] if all_windows else None
            
        except Exception as e:
            self.logger.error(f"Error finding test target window: {e}")
            return None
    
    def _get_method_function(self, method: FallbackMethod) -> Optional[Callable]:
        """
        Get the function for a specific fallback method.
        
        Args:
            method: The fallback method
            
        Returns:
            Optional[Callable]: Method function or None if not found
        """
        for m, func in self._methods:
            if m == method:
                return func
        return None
    
    def get_method_status(self) -> Dict[str, Any]:
        """
        Get status information about all fallback methods.
        
        Returns:
            Dict[str, Any]: Status information
        """
        test_results = self.test_fallback_methods()
        best_method = self.get_best_method()
        
        return {
            'available_methods': [method.value for method, _ in self._methods],
            'test_results': {method.value: result for method, result in test_results.items()},
            'best_method': best_method.value if best_method else None,
            'working_methods': [method.value for method, works in test_results.items() if works],
            'last_test_time': self._last_test_time,
            'cache_valid': time.time() - self._last_test_time < self._test_cache_duration
        }