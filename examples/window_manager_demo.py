"""
Demo script for WindowManager functionality.

This script demonstrates how to use the WindowManager to detect CS2 windows
and monitor window state.
"""

import sys
import time
import logging
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from cs2_alttab.window_manager import WindowManager
from cs2_alttab.logging_config import setup_logging


def main():
    """Main demo function."""
    # Setup logging
    setup_logging()
    logger = logging.getLogger(__name__)
    
    print("CS2 Window Manager Demo")
    print("=" * 40)
    
    # Create window manager
    window_manager = WindowManager()
    
    print("\n1. Checking if CS2 is currently active...")
    is_active = window_manager.is_cs2_active()
    print(f"CS2 is active: {is_active}")
    
    print("\n2. Getting current active window info...")
    active_window = window_manager.get_active_window_info()
    if active_window:
        print(f"Active window: {active_window.title}")
        print(f"Process: {active_window.process_name} (PID: {active_window.process_id})")
    else:
        print("No active window found")
    
    print("\n3. Searching for CS2 windows...")
    cs2_windows = window_manager.find_cs2_windows()
    if cs2_windows:
        print(f"Found {len(cs2_windows)} CS2 window(s):")
        for i, window in enumerate(cs2_windows, 1):
            print(f"  {i}. {window.title}")
            print(f"     Process: {window.process_name} (PID: {window.process_id})")
            print(f"     Visible: {window.is_visible}, Foreground: {window.is_foreground}")
    else:
        print("No CS2 windows found")
    
    print("\n4. Getting CS2 window info...")
    cs2_window = window_manager.get_cs2_window_info()
    if cs2_window:
        print(f"CS2 window: {cs2_window.title}")
        print(f"Process: {cs2_window.process_name} (PID: {cs2_window.process_id})")
    else:
        print("No CS2 window found")
    
    print("\n5. Monitoring CS2 state for 3 seconds...")
    print("(Start CS2 or switch to/from CS2 to see state changes)")
    
    start_time = time.time()
    last_state = None
    
    while time.time() - start_time < 3:
        state = window_manager.monitor_cs2_state()
        
        # Only print when state changes
        if state != last_state:
            print(f"\nState change at {time.strftime('%H:%M:%S')}:")
            print(f"  CS2 is active: {state['cs2_is_active']}")
            
            if state['cs2_window']:
                print(f"  CS2 window: {state['cs2_window']['title']}")
                print(f"  CS2 process: {state['cs2_window']['process_name']}")
            
            if state['active_window']:
                print(f"  Active window: {state['active_window']['title']}")
                print(f"  Active process: {state['active_window']['process_name']}")
            
            if 'error' in state:
                print(f"  Error: {state['error']}")
            
            last_state = state
        
        time.sleep(0.5)  # Check every 500ms
    
    print("\nDemo completed!")
    print("\nNote: This demo uses only standard Windows APIs and is VAC-safe.")
    print("It does not read memory or inject into processes.")


if __name__ == '__main__':
    main()