"""
Windows window management and CS2 process detection.

This module provides functionality to detect active windows and CS2 process
using only standard Windows APIs for VAC safety.
"""

import ctypes
from ctypes import wintypes
import logging
from typing import Optional, List, Dict, Any
import time
from dataclasses import dataclass

# Windows API constants
SW_HIDE = 0
SW_SHOWNORMAL = 1
SW_SHOWMINIMIZED = 2
SW_SHOWMAXIMIZED = 3
SW_SHOWNOACTIVATE = 4
SW_SHOW = 5
SW_MINIMIZE = 6
SW_SHOWMINNOACTIVE = 7
SW_SHOWNA = 8
SW_RESTORE = 9

GW_HWNDFIRST = 0
GW_HWNDLAST = 1
GW_HWNDNEXT = 2
GW_HWNDPREV = 3
GW_OWNER = 4
GW_CHILD = 5

# Windows API function definitions
user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32
psapi = ctypes.windll.psapi

# Function prototypes
user32.GetForegroundWindow.restype = wintypes.HWND
user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.GetWindowTextW.restype = ctypes.c_int
user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
user32.GetWindowTextLengthW.restype = ctypes.c_int
user32.IsWindowVisible.argtypes = [wintypes.HWND]
user32.IsWindowVisible.restype = wintypes.BOOL
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
user32.GetWindowThreadProcessId.restype = wintypes.DWORD
user32.EnumWindows.argtypes = [ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM), wintypes.LPARAM]
user32.EnumWindows.restype = wintypes.BOOL

kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.CloseHandle.restype = wintypes.BOOL

psapi.GetModuleBaseNameW.argtypes = [wintypes.HANDLE, wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
psapi.GetModuleBaseNameW.restype = wintypes.DWORD

# Process access rights
PROCESS_QUERY_INFORMATION = 0x0400
PROCESS_VM_READ = 0x0010


@dataclass
class WindowInfo:
    """Information about a window."""
    hwnd: int
    title: str
    process_id: int
    process_name: str
    is_visible: bool
    is_foreground: bool


class WindowManager:
    """
    Manages window detection and CS2 process monitoring.
    
    Uses only standard Windows APIs for VAC safety - no memory reading
    or process injection.
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self._cs2_process_names = {'cs2.exe', 'cs2'}  # Common CS2 process names
        self._cs2_window_titles = {
            'Counter-Strike 2',
            'CS2',
            'Counter-Strike: Global Offensive',  # Fallback for older versions
        }
        self._last_check_time = 0
        self._check_interval = 0.5  # Check every 500ms to avoid excessive API calls
        self._cached_cs2_active = False
        self._cached_cs2_window = None
    
    def is_cs2_active(self) -> bool:
        """
        Check if CS2 is the currently active (foreground) window.
        
        Returns:
            bool: True if CS2 is the active window, False otherwise
        """
        current_time = time.time()
        
        # Use cached result if within check interval
        if current_time - self._last_check_time < self._check_interval:
            return self._cached_cs2_active
        
        try:
            foreground_hwnd = user32.GetForegroundWindow()
            if not foreground_hwnd:
                self._cached_cs2_active = False
                self._last_check_time = current_time
                return False
            
            window_info = self._get_window_info(foreground_hwnd)
            if not window_info:
                self._cached_cs2_active = False
                self._last_check_time = current_time
                return False
            
            is_cs2 = self._is_cs2_window(window_info)
            self._cached_cs2_active = is_cs2
            self._cached_cs2_window = window_info if is_cs2 else None
            self._last_check_time = current_time
            
            if is_cs2:
                self.logger.debug(f"CS2 is active: {window_info.title} (PID: {window_info.process_id})")
            
            return is_cs2
            
        except Exception as e:
            self.logger.error(f"Error checking if CS2 is active: {e}")
            self._cached_cs2_active = False
            self._last_check_time = current_time
            return False
    
    def get_cs2_window_info(self) -> Optional[WindowInfo]:
        """
        Get information about the CS2 window if it exists.
        
        Returns:
            Optional[WindowInfo]: CS2 window information or None if not found
        """
        if self.is_cs2_active():
            return self._cached_cs2_window
        
        # Search for CS2 window even if not active
        cs2_windows = self.find_cs2_windows()
        return cs2_windows[0] if cs2_windows else None
    
    def find_cs2_windows(self) -> List[WindowInfo]:
        """
        Find all CS2 windows (active or inactive).
        
        Returns:
            List[WindowInfo]: List of CS2 windows found
        """
        cs2_windows = []
        
        def enum_windows_callback(hwnd, lparam):
            try:
                window_info = self._get_window_info(hwnd)
                if window_info and self._is_cs2_window(window_info):
                    cs2_windows.append(window_info)
            except Exception as e:
                self.logger.debug(f"Error processing window {hwnd}: {e}")
            return True  # Continue enumeration
        
        try:
            # Convert Python function to Windows callback
            callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
            callback = callback_type(enum_windows_callback)
            
            user32.EnumWindows(callback, 0)
            
        except Exception as e:
            self.logger.error(f"Error enumerating windows: {e}")
        
        return cs2_windows
    
    def _get_window_info(self, hwnd: int) -> Optional[WindowInfo]:
        """
        Get detailed information about a window.
        
        Args:
            hwnd: Window handle
            
        Returns:
            Optional[WindowInfo]: Window information or None if error
        """
        try:
            # Get window title
            title_length = user32.GetWindowTextLengthW(hwnd)
            if title_length == 0:
                return None
            
            title_buffer = ctypes.create_unicode_buffer(title_length + 1)
            user32.GetWindowTextW(hwnd, title_buffer, title_length + 1)
            title = title_buffer.value
            
            # Get process ID
            process_id = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(process_id))
            
            # Get process name
            process_name = self._get_process_name(process_id.value)
            
            # Check if window is visible
            is_visible = bool(user32.IsWindowVisible(hwnd))
            
            # Check if window is foreground
            foreground_hwnd = user32.GetForegroundWindow()
            is_foreground = (hwnd == foreground_hwnd)
            
            return WindowInfo(
                hwnd=hwnd,
                title=title,
                process_id=process_id.value,
                process_name=process_name,
                is_visible=is_visible,
                is_foreground=is_foreground
            )
            
        except Exception as e:
            self.logger.debug(f"Error getting window info for {hwnd}: {e}")
            return None
    
    def _get_process_name(self, process_id: int) -> str:
        """
        Get the process name for a given process ID.
        
        Args:
            process_id: Process ID
            
        Returns:
            str: Process name or empty string if error
        """
        try:
            # Open process with minimal required access
            process_handle = kernel32.OpenProcess(
                PROCESS_QUERY_INFORMATION | PROCESS_VM_READ,
                False,
                process_id
            )
            
            if not process_handle:
                return ""
            
            try:
                # Get process name
                name_buffer = ctypes.create_unicode_buffer(260)  # MAX_PATH
                name_length = psapi.GetModuleBaseNameW(
                    process_handle,
                    None,  # Get main module
                    name_buffer,
                    260
                )
                
                if name_length > 0:
                    return name_buffer.value
                else:
                    return ""
                    
            finally:
                kernel32.CloseHandle(process_handle)
                
        except Exception as e:
            self.logger.debug(f"Error getting process name for PID {process_id}: {e}")
            return ""
    
    def _is_cs2_window(self, window_info: WindowInfo) -> bool:
        """
        Check if a window belongs to CS2.
        
        Args:
            window_info: Window information
            
        Returns:
            bool: True if this is a CS2 window
        """
        if not window_info.is_visible:
            return False
        
        # Check process name
        process_name_lower = window_info.process_name.lower()
        if any(cs2_name in process_name_lower for cs2_name in self._cs2_process_names):
            return True
        
        # Check window title
        title_lower = window_info.title.lower()
        if any(cs2_title.lower() in title_lower for cs2_title in self._cs2_window_titles):
            return True
        
        return False
    
    def get_active_window_info(self) -> Optional[WindowInfo]:
        """
        Get information about the currently active window.
        
        Returns:
            Optional[WindowInfo]: Active window information or None if error
        """
        try:
            foreground_hwnd = user32.GetForegroundWindow()
            if not foreground_hwnd:
                return None
            
            return self._get_window_info(foreground_hwnd)
            
        except Exception as e:
            self.logger.error(f"Error getting active window info: {e}")
            return None
    
    def monitor_cs2_state(self) -> Dict[str, Any]:
        """
        Get comprehensive CS2 monitoring state.
        
        Returns:
            Dict[str, Any]: Dictionary containing CS2 state information
        """
        try:
            is_active = self.is_cs2_active()
            cs2_window = self.get_cs2_window_info()
            active_window = self.get_active_window_info()
            
            return {
                'cs2_is_active': is_active,
                'cs2_window': {
                    'title': cs2_window.title if cs2_window else None,
                    'process_id': cs2_window.process_id if cs2_window else None,
                    'process_name': cs2_window.process_name if cs2_window else None,
                    'is_visible': cs2_window.is_visible if cs2_window else False,
                } if cs2_window else None,
                'active_window': {
                    'title': active_window.title if active_window else None,
                    'process_name': active_window.process_name if active_window else None,
                } if active_window else None,
                'timestamp': time.time()
            }
            
        except Exception as e:
            self.logger.error(f"Error monitoring CS2 state: {e}")
            return {
                'cs2_is_active': False,
                'cs2_window': None,
                'active_window': None,
                'error': str(e),
                'timestamp': time.time()
            }