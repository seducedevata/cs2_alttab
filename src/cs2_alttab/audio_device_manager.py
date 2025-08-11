"""
Audio device management for the CS2 Audio Alt-Tab system.

This module provides functionality for enumerating, selecting, and managing
Windows audio devices using WASAPI and Windows Core Audio APIs.
"""

import logging
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass
from enum import Enum
import threading
import time

try:
    import pycaw
    from pycaw.pycaw import AudioUtilities
    from comtypes import CLSCTX_ALL
    PYCAW_AVAILABLE = True
except Exception as e:
    logging.error(f"Error importing pycaw or its dependencies: {e}")
    PYCAW_AVAILABLE = False
    logging.warning("pycaw not available - audio device enumeration will be limited")

logger = logging.getLogger(__name__)


class DeviceState(Enum):
    """Audio device state enumeration."""
    ACTIVE = "active"
    DISABLED = "disabled"
    NOT_PRESENT = "not_present"
    UNPLUGGED = "unplugged"


class DeviceType(Enum):
    """Audio device type enumeration."""
    RENDER = "render"  # Output devices (speakers, headphones)
    CAPTURE = "capture"  # Input devices (microphones)


@dataclass
class AudioDevice:
    """
    Represents an audio device with its properties and capabilities.
    """
    device_id: str
    name: str
    description: str
    device_type: DeviceType
    state: DeviceState
    is_default: bool
    is_default_communications: bool
    volume_level: Optional[float] = None
    is_muted: Optional[bool] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert device to dictionary for serialization."""
        return {
            'device_id': self.device_id,
            'name': self.name,
            'description': self.description,
            'device_type': self.device_type.value,
            'state': self.state.value,
            'is_default': self.is_default,
            'is_default_communications': self.is_default_communications,
            'volume_level': self.volume_level,
            'is_muted': self.is_muted
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'AudioDevice':
        """Create AudioDevice from dictionary."""
        return cls(
            device_id=data['device_id'],
            name=data['name'],
            description=data['description'],
            device_type=DeviceType(data['device_type']),
            state=DeviceState(data['state']),
            is_default=data['is_default'],
            is_default_communications=data['is_default_communications'],
            volume_level=data.get('volume_level'),
            is_muted=data.get('is_muted')
        )


class AudioDeviceManager:
    """
    Manages Windows audio devices for the CS2 Audio Alt-Tab system.
    
    Provides functionality for device enumeration, selection, monitoring,
    and integration with the Windows Core Audio APIs.
    """
    
    def __init__(self):
        """Initialize audio device manager."""
        self._devices_cache: Dict[str, AudioDevice] = {}
        self._cache_timestamp = 0
        self._cache_duration = 5.0  # Cache devices for 5 seconds
        self._lock = threading.Lock()
        
        if not PYCAW_AVAILABLE:
            logger.warning("pycaw not available - using fallback device enumeration")
    
    def enumerate_devices(self, device_type: Optional[DeviceType] = None, 
                         refresh_cache: bool = False) -> List[AudioDevice]:
        """
        Enumerate available audio devices.
        
        Args:
            device_type: Filter by device type (render/capture). None for all.
            refresh_cache: Force refresh of device cache.
            
        Returns:
            List of available AudioDevice objects.
        """
        with self._lock:
            current_time = time.time()
            
            # Check if cache is still valid
            if not refresh_cache and (current_time - self._cache_timestamp) < self._cache_duration:
                devices = list(self._devices_cache.values())
            else:
                # Refresh device cache
                devices = self._enumerate_devices_internal()
                self._devices_cache = {device.device_id: device for device in devices}
                self._cache_timestamp = current_time
            
            # Filter by device type if specified
            if device_type is not None:
                devices = [d for d in devices if d.device_type == device_type]
            
            return devices
    
    def _enumerate_devices_internal(self) -> List[AudioDevice]:
        """Internal method to enumerate devices using available APIs."""
        devices = []
        
        if PYCAW_AVAILABLE:
            devices.extend(self._enumerate_with_pycaw())
        else:
            devices.extend(self._enumerate_fallback())
        
        return devices
    
    def _enumerate_with_pycaw(self) -> List[AudioDevice]:
        """Enumerate devices using pycaw library."""
        devices = []
        
        try:
            # Get render devices (output)
            render_devices = AudioUtilities.GetSpeakers()
            default_render = AudioUtilities.GetSpeakers()
            default_comm_render = AudioUtilities.GetSpeakers()  # Simplified for demo
            
            # Note: This is a simplified implementation
            # In a full implementation, you would iterate through all devices
            # using the Windows Core Audio APIs through pycaw
            
            if render_devices:
                device = AudioDevice(
                    device_id="default_render",
                    name="Default Audio Device",
                    description="System default audio output device",
                    device_type=DeviceType.RENDER,
                    state=DeviceState.ACTIVE,
                    is_default=True,
                    is_default_communications=True
                )
                
                # Try to get volume information
                try:
                    interface = render_devices.Activate(AudioEndpointVolume._iid_, CLSCTX_ALL, None)
                    volume = interface.QueryInterface(AudioEndpointVolume)
                    device.volume_level = volume.GetMasterScalarVolume()
                    device.is_muted = volume.GetMute()
                except Exception as e:
                    logger.debug(f"Could not get volume info for default device: {e}")
                
                devices.append(device)
            
            logger.info(f"Enumerated {len(devices)} devices using pycaw")
            
        except Exception as e:
            logger.error(f"Failed to enumerate devices with pycaw: {e}")
            # Fall back to basic enumeration
            devices.extend(self._enumerate_fallback())
        
        return devices
    
    def _enumerate_fallback(self) -> List[AudioDevice]:
        """Fallback device enumeration when pycaw is not available."""
        devices = []
        
        # Create a basic default device entry
        default_device = AudioDevice(
            device_id="default",
            name="Default Audio Device",
            description="System default audio device (fallback)",
            device_type=DeviceType.RENDER,
            state=DeviceState.ACTIVE,
            is_default=True,
            is_default_communications=True
        )
        devices.append(default_device)
        
        logger.info("Using fallback device enumeration")
        return devices
    
    def get_device_by_id(self, device_id: str) -> Optional[AudioDevice]:
        """
        Get device by its ID.
        
        Args:
            device_id: Device identifier.
            
        Returns:
            AudioDevice if found, None otherwise.
        """
        devices = self.enumerate_devices()
        for device in devices:
            if device.device_id == device_id:
                return device
        return None
    
    def get_default_device(self, device_type: DeviceType = DeviceType.RENDER) -> Optional[AudioDevice]:
        """
        Get the default audio device of specified type.
        
        Args:
            device_type: Type of device to get default for.
            
        Returns:
            Default AudioDevice if found, None otherwise.
        """
        devices = self.enumerate_devices(device_type)
        for device in devices:
            if device.is_default:
                return device
        
        # If no default found, return first available device
        if devices:
            return devices[0]
        
        return None
    
    def get_device_names(self, device_type: Optional[DeviceType] = None) -> List[str]:
        """
        Get list of device names for UI display.
        
        Args:
            device_type: Filter by device type. None for all.
            
        Returns:
            List of device names.
        """
        devices = self.enumerate_devices(device_type)
        return [device.name for device in devices]
    
    def get_device_choices(self, device_type: Optional[DeviceType] = None) -> List[Tuple[str, str]]:
        """
        Get list of (device_id, display_name) tuples for UI selection.
        
        Args:
            device_type: Filter by device type. None for all.
            
        Returns:
            List of (device_id, display_name) tuples.
        """
        devices = self.enumerate_devices(device_type)
        choices = []
        
        for device in devices:
            display_name = device.name
            if device.is_default:
                display_name += " (Default)"
            if device.state != DeviceState.ACTIVE:
                display_name += f" ({device.state.value})"
            
            choices.append((device.device_id, display_name))
        
        return choices
    
    def validate_device_id(self, device_id: str) -> bool:
        """
        Validate that a device ID corresponds to an available device.
        
        Args:
            device_id: Device ID to validate.
            
        Returns:
            True if device is available, False otherwise.
        """
        if not device_id:
            return False
        
        device = self.get_device_by_id(device_id)
        return device is not None and device.state == DeviceState.ACTIVE
    
    def get_device_info(self, device_id: str) -> Dict[str, Any]:
        """
        Get detailed information about a specific device.
        
        Args:
            device_id: Device ID to get info for.
            
        Returns:
            Dictionary with device information.
        """
        device = self.get_device_by_id(device_id)
        if device is None:
            return {'error': f'Device not found: {device_id}'}
        
        info = device.to_dict()
        info['is_available'] = device.state == DeviceState.ACTIVE
        info['last_checked'] = time.time()
        
        return info
    
    def refresh_devices(self) -> int:
        """
        Force refresh of device cache.
        
        Returns:
            Number of devices found after refresh.
        """
        devices = self.enumerate_devices(refresh_cache=True)
        logger.info(f"Device cache refreshed: {len(devices)} devices found")
        return len(devices)
    
    def monitor_device_changes(self, callback, interval: float = 2.0) -> None:
        """
        Monitor for device changes and call callback when changes detected.
        
        Args:
            callback: Function to call when devices change.
            interval: Check interval in seconds.
            
        Note:
            This is a basic polling implementation. A production version
            would use Windows device change notifications.
        """
        def monitor_thread():
            last_devices = set()
            
            while True:
                try:
                    current_devices = set(d.device_id for d in self.enumerate_devices(refresh_cache=True))
                    
                    if current_devices != last_devices:
                        logger.info("Audio device changes detected")
                        callback(current_devices, last_devices)
                        last_devices = current_devices
                    
                    time.sleep(interval)
                    
                except Exception as e:
                    logger.error(f"Error in device monitoring: {e}")
                    time.sleep(interval)
        
        monitor_thread_obj = threading.Thread(target=monitor_thread, daemon=True)
        monitor_thread_obj.start()
        logger.info(f"Started device monitoring with {interval}s interval")
    
    def get_system_audio_info(self) -> Dict[str, Any]:
        """
        Get general system audio information.
        
        Returns:
            Dictionary with system audio information.
        """
        try:
            devices = self.enumerate_devices()
            render_devices = [d for d in devices if d.device_type == DeviceType.RENDER]
            capture_devices = [d for d in devices if d.device_type == DeviceType.CAPTURE]
            
            default_render = self.get_default_device(DeviceType.RENDER)
            default_capture = self.get_default_device(DeviceType.CAPTURE)
            
            return {
                'total_devices': len(devices),
                'render_devices': len(render_devices),
                'capture_devices': len(capture_devices),
                'default_render_device': default_render.name if default_render else None,
                'default_capture_device': default_capture.name if default_capture else None,
                'pycaw_available': PYCAW_AVAILABLE,
                'cache_timestamp': self._cache_timestamp,
                'cache_age_seconds': time.time() - self._cache_timestamp
            }
            
        except Exception as e:
            logger.error(f"Failed to get system audio info: {e}")
            return {'error': str(e)}