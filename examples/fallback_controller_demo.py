"""
Demo script for fallback controller functionality.

This script demonstrates the fallback trigger methods for fullscreen compatibility.
It shows how to test different fallback methods and use them when the primary
SendInput method fails.
"""

import asyncio
import time
import logging
from pathlib import Path
import sys

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cs2_alttab.fallback_controller import FallbackController, FallbackMethod
from cs2_alttab.alttab_controller import AltTabController
from cs2_alttab.logging_config import setup_logging


def print_separator(title: str):
    """Print a formatted separator with title."""
    print(f"\n{'='*60}")
    print(f" {title}")
    print(f"{'='*60}")


def print_fallback_result(result):
    """Print formatted fallback result."""
    status = "✓ SUCCESS" if result.success else "✗ FAILED"
    print(f"  {status} - {result.method.value}")
    print(f"    Duration: {result.duration_ms:.1f}ms")
    if result.target_window:
        print(f"    Target: {result.target_window}")
    if result.error_message:
        print(f"    Error: {result.error_message}")


def print_method_status(status):
    """Print formatted method status."""
    print(f"Available methods: {len(status['available_methods'])}")
    print(f"Working methods: {len(status['working_methods'])}")
    print(f"Best method: {status['best_method'] or 'None'}")
    
    print("\nMethod details:")
    for method_name, result in status['test_results'].items():
        status_icon = "✓" if result else "✗"
        print(f"  {status_icon} {method_name}")


async def demo_fallback_controller():
    """Demonstrate fallback controller functionality."""
    print_separator("Fallback Controller Demo")
    
    # Initialize fallback controller
    print("Initializing fallback controller...")
    fallback_controller = FallbackController()
    
    # Test all fallback methods
    print_separator("Testing Fallback Methods")
    print("Testing which fallback methods work on this system...")
    
    test_results = fallback_controller.test_fallback_methods()
    
    print(f"\nTest Results:")
    for method, works in test_results.items():
        status = "✓ Working" if works else "✗ Not working"
        print(f"  {status} - {method.value}")
    
    # Get best method
    best_method = fallback_controller.get_best_method()
    if best_method:
        print(f"\nBest available method: {best_method.value}")
    else:
        print("\nNo fallback methods are working!")
        return
    
    # Get method status
    print_separator("Method Status Information")
    status = fallback_controller.get_method_status()
    print_method_status(status)
    
    # Demonstrate triggering fallback
    print_separator("Triggering Fallback Methods")
    print("Attempting to trigger window switching using fallback methods...")
    print("Note: This will actually switch windows if successful!")
    
    # Ask user for confirmation
    response = input("\nDo you want to proceed with actual window switching? (y/N): ")
    if response.lower() != 'y':
        print("Skipping actual window switching demo.")
        return
    
    # Try each working method
    working_methods = [method for method, works in test_results.items() if works]
    
    for method in working_methods:
        print(f"\nTrying {method.value}...")
        result = fallback_controller.trigger_fallback(method)
        print_fallback_result(result)
        
        if result.success:
            print("  Window switching successful!")
            # Wait a moment before trying next method
            await asyncio.sleep(2)
        else:
            print("  Window switching failed.")
    
    # Try auto-selection (best method first)
    print(f"\nTrying auto-selection (best method first)...")
    result = fallback_controller.trigger_fallback()
    print_fallback_result(result)


async def demo_integrated_controller():
    """Demonstrate integrated Alt+Tab controller with fallback."""
    print_separator("Integrated Controller with Fallback Demo")
    
    # Initialize controller with fallback enabled
    print("Initializing Alt+Tab controller with fallback enabled...")
    controller = AltTabController(
        throttle_delay_ms=1000,  # 1 second throttle
        timeout_ms=200,          # 200ms timeout
        enable_fallback=True     # Enable fallback methods
    )
    
    # Test all trigger methods
    print_separator("Testing All Trigger Methods")
    test_results = controller.test_trigger_methods()
    
    print("Primary method:")
    primary = test_results['primary_method']
    print(f"  {primary['name']} - {primary['notes']}")
    
    print(f"\nFallback methods ({len(test_results['fallback_methods'])}):")
    for method_name, info in test_results['fallback_methods'].items():
        status = "✓ Working" if info['working'] else "✗ Not working"
        print(f"  {status} - {method_name}")
        print(f"    {info['notes']}")
    
    print(f"\nRecommendations:")
    for rec in test_results['recommendations']:
        print(f"  • {rec}")
    
    # Set preferred fallback method
    best_fallback = controller.fallback_controller.get_best_method()
    if best_fallback:
        controller.set_preferred_fallback_method(best_fallback)
        print(f"\nSet preferred fallback method: {best_fallback.value}")
    
    # Show statistics
    print_separator("Controller Statistics")
    stats = controller.get_statistics()
    
    print(f"Fallback enabled: {stats['fallback_enabled']}")
    print(f"Preferred fallback method: {stats['preferred_fallback_method']}")
    print(f"Total attempts: {stats['total_attempts']}")
    print(f"Fallback attempts: {stats['fallback_attempts']}")
    print(f"Fallback success rate: {stats['fallback_success_rate']:.1f}%")
    
    if 'fallback_status' in stats:
        print(f"\nFallback status:")
        fallback_status = stats['fallback_status']
        print(f"  Working methods: {len(fallback_status['working_methods'])}/{len(fallback_status['available_methods'])}")
        print(f"  Best method: {fallback_status['best_method']}")
    
    # Demonstrate simulated trigger with fallback
    print_separator("Simulated Trigger with Fallback")
    print("This demonstrates what happens when primary method fails...")
    
    # Temporarily disable primary method by mocking failure
    original_simulate = controller.simulator.simulate_alt_tab
    
    def mock_failed_simulate():
        from cs2_alttab.alttab_controller import TriggerAttempt, TriggerResult
        return TriggerAttempt(
            timestamp=time.time(),
            result=TriggerResult.FAILED,
            duration_ms=10.0,
            error_message="Simulated SendInput failure"
        )
    
    controller.simulator.simulate_alt_tab = mock_failed_simulate
    
    # Ask user for confirmation
    response = input("\nDo you want to simulate a trigger attempt with fallback? (y/N): ")
    if response.lower() == 'y':
        print("Simulating trigger attempt...")
        
        # Mock CS2 as active
        controller.window_manager.is_cs2_active = lambda: True
        
        result = await controller.trigger_alt_tab()
        
        print(f"\nTrigger result: {result.result.value}")
        print(f"Duration: {result.duration_ms:.1f}ms")
        if result.fallback_method:
            print(f"Fallback method used: {result.fallback_method}")
            print(f"Fallback target: {result.fallback_target}")
        if result.error_message:
            print(f"Message: {result.error_message}")
        
        # Show updated statistics
        stats = controller.get_statistics()
        print(f"\nUpdated statistics:")
        print(f"  Total attempts: {stats['total_attempts']}")
        print(f"  Successful attempts: {stats['successful_attempts']}")
        print(f"  Failed attempts: {stats['failed_attempts']}")
        print(f"  Fallback attempts: {stats['fallback_attempts']}")
        print(f"  Fallback successes: {stats['fallback_successes']}")
        print(f"  Success rate: {stats['success_rate']:.1f}%")
    
    # Restore original method
    controller.simulator.simulate_alt_tab = original_simulate


async def main():
    """Main demo function."""
    # Setup logging
    setup_logging(level=logging.INFO)
    
    print("Fallback Controller Demo")
    print("This demo shows fallback trigger methods for fullscreen compatibility.")
    print("These methods are used when the primary SendInput Alt+Tab fails.")
    
    try:
        # Demo standalone fallback controller
        await demo_fallback_controller()
        
        # Demo integrated controller
        await demo_integrated_controller()
        
        print_separator("Demo Complete")
        print("The fallback controller provides alternative window switching methods")
        print("for situations where the primary SendInput method doesn't work,")
        print("such as in fullscreen exclusive mode or due to security restrictions.")
        
    except KeyboardInterrupt:
        print("\nDemo interrupted by user.")
    except Exception as e:
        print(f"\nDemo error: {e}")
        logging.exception("Demo error")


if __name__ == "__main__":
    asyncio.run(main())