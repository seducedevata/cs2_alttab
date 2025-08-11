"""
Demo script for Alt+Tab controller functionality.

This script demonstrates the Alt+Tab controller components including
keystroke simulation, throttling, and CS2 window detection.
"""

import asyncio
import time
import logging
from pathlib import Path
import sys

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from cs2_alttab.alttab_controller import (
    AltTabController,
    ActionThrottler,
    KeystrokeSimulator,
    TriggerResult
)
from cs2_alttab.logging_config import setup_logging


async def demo_action_throttler():
    """Demonstrate ActionThrottler functionality."""
    print("\n=== ActionThrottler Demo ===")
    
    throttler = ActionThrottler(throttle_delay_ms=2000)  # 2 second delay
    
    print("Testing throttling behavior:")
    
    # First action should be allowed
    print(f"Can trigger initially: {throttler.can_trigger()}")
    throttler.record_action()
    print("Action recorded")
    
    # Immediate second action should be throttled
    print(f"Can trigger immediately after: {throttler.can_trigger()}")
    print(f"Remaining delay: {throttler.get_remaining_delay():.0f}ms")
    
    # Wait and check again
    print("Waiting 1 second...")
    await asyncio.sleep(1)
    print(f"Can trigger after 1s: {throttler.can_trigger()}")
    print(f"Remaining delay: {throttler.get_remaining_delay():.0f}ms")
    
    # Wait for throttle to expire
    print("Waiting for throttle to expire...")
    await asyncio.sleep(1.5)
    print(f"Can trigger after 2.5s total: {throttler.can_trigger()}")
    print(f"Remaining delay: {throttler.get_remaining_delay():.0f}ms")


async def demo_keystroke_simulator():
    """Demonstrate KeystrokeSimulator functionality."""
    print("\n=== KeystrokeSimulator Demo ===")
    
    simulator = KeystrokeSimulator(timeout_ms=200)
    
    print("Testing Alt+Tab simulation (this will actually trigger Alt+Tab!):")
    print("Make sure you have another window open to see the effect.")
    
    # Wait for user confirmation
    input("Press Enter to simulate Alt+Tab (or Ctrl+C to skip)...")
    
    try:
        result = simulator.simulate_alt_tab()
        print(f"Result: {result.result.value}")
        print(f"Duration: {result.duration_ms:.1f}ms")
        if result.error_message:
            print(f"Error: {result.error_message}")
    except KeyboardInterrupt:
        print("Skipped Alt+Tab simulation")


async def demo_alttab_controller():
    """Demonstrate full AltTabController functionality."""
    print("\n=== AltTabController Demo ===")
    
    controller = AltTabController(throttle_delay_ms=3000, timeout_ms=200)
    
    # Register callback to show trigger attempts
    def on_trigger(attempt):
        print(f"  Trigger attempt: {attempt.result.value} ({attempt.duration_ms:.1f}ms)")
        if attempt.error_message:
            print(f"  Error: {attempt.error_message}")
    
    controller.register_trigger_callback(on_trigger)
    
    print("Testing Alt+Tab controller conditions:")
    
    # Check current state
    stats = controller.get_statistics()
    print(f"CS2 is active: {stats['cs2_is_active']}")
    print(f"Can trigger now: {controller.can_trigger_now()}")
    
    # Test trigger attempt
    print("\nAttempting Alt+Tab trigger...")
    result = await controller.trigger_alt_tab()
    
    print(f"Result: {result.result.value}")
    if result.error_message:
        print(f"Reason: {result.error_message}")
    
    # Show statistics
    stats = controller.get_statistics()
    print(f"\nStatistics:")
    print(f"  Total attempts: {stats['total_attempts']}")
    print(f"  Successful: {stats['successful_attempts']}")
    print(f"  Failed: {stats['failed_attempts']}")
    print(f"  Throttled: {stats['throttled_attempts']}")
    print(f"  Success rate: {stats['success_rate']:.1f}%")
    
    # Test rapid triggers to show throttling
    print(f"\nTesting throttling with rapid triggers...")
    for i in range(3):
        print(f"Trigger attempt {i+2}:")
        result = await controller.trigger_alt_tab()
        print(f"  Result: {result.result.value}")
        if result.error_message:
            print(f"  Reason: {result.error_message}")
        await asyncio.sleep(0.5)
    
    # Final statistics
    stats = controller.get_statistics()
    print(f"\nFinal Statistics:")
    print(f"  Total attempts: {stats['total_attempts']}")
    print(f"  Successful: {stats['successful_attempts']}")
    print(f"  Failed: {stats['failed_attempts']}")
    print(f"  Throttled: {stats['throttled_attempts']}")
    print(f"  Success rate: {stats['success_rate']:.1f}%")


async def demo_timing_validation():
    """Demonstrate timing validation."""
    print("\n=== Timing Validation Demo ===")
    
    # Test with very short timeout to trigger timeout condition
    simulator = KeystrokeSimulator(timeout_ms=1)  # 1ms timeout (impossible)
    
    print("Testing with 1ms timeout (should timeout):")
    result = simulator.simulate_alt_tab()
    print(f"Result: {result.result.value}")
    print(f"Duration: {result.duration_ms:.1f}ms")
    if result.error_message:
        print(f"Error: {result.error_message}")
    
    # Test with reasonable timeout
    simulator.set_timeout(200)
    print(f"\nTesting with 200ms timeout:")
    result = simulator.simulate_alt_tab()
    print(f"Result: {result.result.value}")
    print(f"Duration: {result.duration_ms:.1f}ms")


async def main():
    """Run all demos."""
    # Setup logging
    setup_logging()
    
    print("Alt+Tab Controller Demo")
    print("======================")
    print("This demo shows the Alt+Tab controller functionality.")
    print("Some tests will actually trigger Alt+Tab, so have other windows ready!")
    
    try:
        # Run demos
        await demo_action_throttler()
        
        # Ask before running keystroke demos
        print("\n" + "="*50)
        response = input("Run keystroke simulation demos? (y/n): ").lower().strip()
        
        if response == 'y':
            await demo_keystroke_simulator()
            await demo_alttab_controller()
            await demo_timing_validation()
        else:
            print("Skipped keystroke simulation demos")
        
        print("\n" + "="*50)
        print("Demo completed!")
        
    except KeyboardInterrupt:
        print("\nDemo interrupted by user")
    except Exception as e:
        print(f"\nDemo error: {e}")
        logging.exception("Demo error")


if __name__ == '__main__':
    asyncio.run(main())