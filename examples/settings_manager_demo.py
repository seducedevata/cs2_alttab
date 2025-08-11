"""
Demo script for the SettingsManager and AudioDeviceManager classes.

This script demonstrates the configuration management system including:
- Loading and saving configuration
- Profile management
- Import/export functionality
- Audio device enumeration and selection
"""

import sys
import tempfile
import shutil
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cs2_alttab.settings_manager import SettingsManager
from cs2_alttab.audio_device_manager import AudioDeviceManager, DeviceType
from cs2_alttab.models import AppConfig


def demo_settings_manager():
    """Demonstrate SettingsManager functionality."""
    print("=== SettingsManager Demo ===")
    
    # Create temporary directory for demo
    temp_dir = tempfile.mkdtemp()
    print(f"Using temporary config directory: {temp_dir}")
    
    try:
        # Initialize settings manager
        settings = SettingsManager(Path(temp_dir))
        
        # Load default configuration
        print("\n1. Loading default configuration...")
        config = settings.load_config()
        print(f"   Default confidence threshold: {config.confidence_threshold}")
        print(f"   Default throttle delay: {config.throttle_delay_ms}ms")
        print(f"   Enabled sounds: {len(config.enabled_sounds)}")
        
        # Update configuration
        print("\n2. Updating configuration...")
        success = settings.update_config(
            confidence_threshold=0.95,
            throttle_delay_ms=1500,
            audio_device_id="custom_device"
        )
        print(f"   Update successful: {success}")
        
        updated_config = settings.get_current_config()
        print(f"   New confidence threshold: {updated_config.confidence_threshold}")
        print(f"   New audio device: {updated_config.audio_device_id}")
        
        # Save as profile
        print("\n3. Saving configuration as profile...")
        profile_saved = settings.save_profile("gaming_profile", updated_config)
        print(f"   Profile saved: {profile_saved}")
        
        # List profiles
        profiles = settings.list_profiles()
        print(f"   Available profiles: {profiles}")
        
        # Create another profile
        competitive_config = AppConfig(
            confidence_threshold=0.99,
            throttle_delay_ms=1000,
            audio_device_id="headset_device",
            enabled_sounds=["Counter-Terrorists win", "Terrorists win"]
        )
        settings.save_profile("competitive_profile", competitive_config)
        
        # List profiles again
        profiles = settings.list_profiles()
        print(f"   Updated profiles: {profiles}")
        
        # Load and apply profile
        print("\n4. Loading and applying profile...")
        loaded_config = settings.load_profile("competitive_profile")
        if loaded_config:
            print(f"   Loaded profile confidence: {loaded_config.confidence_threshold}")
            print(f"   Loaded profile sounds: {len(loaded_config.enabled_sounds)}")
            
            # Apply the profile
            applied = settings.apply_profile("competitive_profile")
            print(f"   Profile applied: {applied}")
        
        # Export configuration
        print("\n5. Exporting configuration...")
        export_path = Path(temp_dir) / "config_export.json"
        exported = settings.export_config(export_path, include_profiles=True)
        print(f"   Export successful: {exported}")
        print(f"   Export file size: {export_path.stat().st_size} bytes")
        
        # Reset to defaults
        print("\n6. Resetting to defaults...")
        reset_success = settings.reset_to_defaults()
        print(f"   Reset successful: {reset_success}")
        
        reset_config = settings.get_current_config()
        print(f"   Reset confidence threshold: {reset_config.confidence_threshold}")
        
        # Import configuration
        print("\n7. Importing configuration...")
        imported = settings.import_config(export_path)
        print(f"   Import successful: {imported}")
        
        imported_config = settings.get_current_config()
        print(f"   Imported confidence threshold: {imported_config.confidence_threshold}")
        
        # Get configuration info
        print("\n8. Configuration information...")
        info = settings.get_config_info()
        print(f"   Config file exists: {info['config_exists']}")
        print(f"   Available profiles: {len(info['available_profiles'])}")
        print(f"   Configuration valid: {info['is_valid']}")
        
    finally:
        # Clean up temporary directory
        shutil.rmtree(temp_dir)
        print(f"\nCleaned up temporary directory: {temp_dir}")


def demo_audio_device_manager():
    """Demonstrate AudioDeviceManager functionality."""
    print("\n=== AudioDeviceManager Demo ===")
    
    # Initialize device manager
    device_manager = AudioDeviceManager()
    
    # Enumerate all devices
    print("\n1. Enumerating all audio devices...")
    all_devices = device_manager.enumerate_devices()
    print(f"   Found {len(all_devices)} total devices")
    
    for device in all_devices:
        status = "DEFAULT" if device.is_default else "AVAILABLE"
        print(f"   - {device.name} ({device.device_type.value}) [{status}]")
    
    # Get render devices only
    print("\n2. Enumerating render devices...")
    render_devices = device_manager.enumerate_devices(DeviceType.RENDER)
    print(f"   Found {len(render_devices)} render devices")
    
    # Get default devices
    print("\n3. Getting default devices...")
    default_render = device_manager.get_default_device(DeviceType.RENDER)
    if default_render:
        print(f"   Default render device: {default_render.name}")
        print(f"   Device ID: {default_render.device_id}")
        if default_render.volume_level is not None:
            print(f"   Volume level: {default_render.volume_level:.2f}")
        if default_render.is_muted is not None:
            print(f"   Muted: {default_render.is_muted}")
    else:
        print("   No default render device found")
    
    default_capture = device_manager.get_default_device(DeviceType.CAPTURE)
    if default_capture:
        print(f"   Default capture device: {default_capture.name}")
    else:
        print("   No default capture device found")
    
    # Get device choices for UI
    print("\n4. Getting device choices for UI...")
    choices = device_manager.get_device_choices(DeviceType.RENDER)
    print("   Available choices:")
    for device_id, display_name in choices:
        print(f"   - {device_id}: {display_name}")
    
    # Validate device IDs
    print("\n5. Validating device IDs...")
    if render_devices:
        valid_id = render_devices[0].device_id
        print(f"   '{valid_id}' is valid: {device_manager.validate_device_id(valid_id)}")
    
    print(f"   'nonexistent' is valid: {device_manager.validate_device_id('nonexistent')}")
    print(f"   Empty string is valid: {device_manager.validate_device_id('')}")
    
    # Get device information
    print("\n6. Getting detailed device information...")
    if render_devices:
        device_id = render_devices[0].device_id
        info = device_manager.get_device_info(device_id)
        print(f"   Device info for '{device_id}':")
        for key, value in info.items():
            if key != 'last_checked':  # Skip timestamp for cleaner output
                print(f"     {key}: {value}")
    
    # Get system audio information
    print("\n7. System audio information...")
    system_info = device_manager.get_system_audio_info()
    print(f"   Total devices: {system_info['total_devices']}")
    print(f"   Render devices: {system_info['render_devices']}")
    print(f"   Capture devices: {system_info['capture_devices']}")
    print(f"   pycaw available: {system_info['pycaw_available']}")
    
    # Refresh device cache
    print("\n8. Refreshing device cache...")
    device_count = device_manager.refresh_devices()
    print(f"   Refreshed cache with {device_count} devices")


def demo_integration():
    """Demonstrate integration between SettingsManager and AudioDeviceManager."""
    print("\n=== Integration Demo ===")
    
    # Create temporary directory for demo
    temp_dir = tempfile.mkdtemp()
    
    try:
        settings = SettingsManager(Path(temp_dir))
        device_manager = AudioDeviceManager()
        
        # Get available audio devices
        devices = device_manager.enumerate_devices(DeviceType.RENDER)
        
        if devices:
            # Select first available device
            selected_device = devices[0]
            print(f"Selected audio device: {selected_device.name}")
            
            # Update configuration with selected device
            success = settings.update_config(
                audio_device_id=selected_device.device_id,
                confidence_threshold=0.85
            )
            print(f"Configuration updated: {success}")
            
            # Validate the device ID in configuration
            config = settings.get_current_config()
            is_valid = device_manager.validate_device_id(config.audio_device_id)
            print(f"Configured device is valid: {is_valid}")
            
            # Get device information for configured device
            device_info = device_manager.get_device_info(config.audio_device_id)
            if 'error' not in device_info:
                print(f"Configured device name: {device_info['name']}")
                print(f"Device is available: {device_info['is_available']}")
            
            # Save as profile with device information
            profile_name = f"profile_for_{selected_device.name.replace(' ', '_').lower()}"
            profile_saved = settings.save_profile(profile_name, config)
            print(f"Device-specific profile saved: {profile_saved}")
        
        else:
            print("No audio devices available for integration demo")
    
    finally:
        shutil.rmtree(temp_dir)


def main():
    """Run all demos."""
    print("CS2 Audio Alt-Tab Configuration Management Demo")
    print("=" * 50)
    
    try:
        demo_settings_manager()
        demo_audio_device_manager()
        demo_integration()
        
        print("\n" + "=" * 50)
        print("Demo completed successfully!")
        
    except Exception as e:
        print(f"\nDemo failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())