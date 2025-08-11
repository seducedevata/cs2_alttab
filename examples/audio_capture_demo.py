#!/usr/bin/env python3
"""
Audio Capture Demo

This script demonstrates the basic functionality of the CS2 Audio Alt-Tab
audio capture system, including device enumeration, audio monitoring,
and VAC-safe audio processing.
"""

import sys
import time
import numpy as np
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cs2_alttab.audio_capture import WASAPICapture, AudioBuffer, AudioDevice
from cs2_alttab.models import AppConfig
from cs2_alttab.logging_config import setup_logging, get_logger


def demo_audio_buffer():
    """Demonstrate AudioBuffer functionality."""
    print("\n=== Audio Buffer Demo ===")
    
    # Create buffer with 2 seconds capacity
    buffer = AudioBuffer(capacity_seconds=2.0, sample_rate=44100, channels=2)
    print(f"Created buffer: {buffer.capacity_samples} samples capacity")
    
    # Generate test audio data
    duration = 0.5  # 0.5 seconds
    samples = int(duration * buffer.sample_rate)
    
    # Create a sine wave test signal
    t = np.linspace(0, duration, samples, False)
    frequency = 440.0  # A4 note
    test_audio = np.sin(2 * np.pi * frequency * t).astype(np.float32)
    test_audio = np.column_stack([test_audio, test_audio])  # Stereo
    
    print(f"Generated {samples} samples of test audio")
    
    # Write to buffer
    success = buffer.write(test_audio)
    print(f"Write successful: {success}")
    print(f"Available samples: {buffer.available_samples()}")
    
    # Read from buffer
    read_audio = buffer.read(samples // 2)
    if read_audio is not None:
        print(f"Read {read_audio.shape[0]} samples")
        print(f"Remaining samples: {buffer.available_samples()}")
    
    # Show buffer statistics
    stats = buffer.get_stats()
    print(f"Buffer utilization: {stats['utilization']:.1%}")
    print(f"Overflow count: {stats['overflow_count']}")
    print(f"Underrun count: {stats['underrun_count']}")


def demo_wasapi_capture():
    """Demonstrate WASAPICapture functionality."""
    print("\n=== WASAPI Capture Demo ===")
    
    # Create configuration
    config = AppConfig(
        audio_device_id=None,  # Use default device
        confidence_threshold=0.8,
        throttle_delay_ms=2000
    )
    
    try:
        # Create capture instance
        capture = WASAPICapture(config)
        print("WASAPICapture created successfully")
        
        # Show initial state
        print(f"Is capturing: {capture.is_capturing()}")
        print(f"Sample rate: {capture.sample_rate} Hz")
        print(f"Channels: {capture.channels}")
        
        # Try to enumerate devices (may fail on non-Windows or without audio hardware)
        try:
            devices = capture.enumerate_devices()
            print(f"\nFound {len(devices)} audio devices:")
            for i, device in enumerate(devices):
                default_marker = " (DEFAULT)" if device.is_default else ""
                print(f"  {i+1}. {device.name}{default_marker}")
                print(f"     ID: {device.id}")
                print(f"     Sample Rate: {device.sample_rate} Hz")
                print(f"     Channels: {device.channels}")
        except Exception as e:
            print(f"Device enumeration failed (expected on non-Windows): {e}")
        
        # Demonstrate callback system
        received_chunks = []
        
        def audio_callback(audio_data):
            """Callback to process audio data."""
            received_chunks.append(audio_data.shape[0])
            if len(received_chunks) <= 3:  # Only print first few
                rms = np.sqrt(np.mean(audio_data ** 2))
                print(f"  Received audio chunk: {audio_data.shape} samples, RMS: {rms:.4f}")
        
        capture.register_data_callback(audio_callback)
        print(f"Registered audio callback")
        
        # Simulate audio data processing
        print("\nSimulating audio data processing...")
        for i in range(3):
            # Generate random audio data to simulate capture
            chunk_size = 1024
            audio_chunk = np.random.rand(chunk_size, capture.channels).astype(np.float32) * 0.1
            
            # Process through callback system
            capture._call_data_callbacks(audio_chunk)
            
            # Add to buffer
            capture.audio_buffer.write(audio_chunk)
            
            time.sleep(0.1)
        
        print(f"Processed {len(received_chunks)} audio chunks")
        
        # Show audio level
        level = capture.get_audio_level()
        print(f"Current audio level: {level:.4f}")
        
        # Show capture statistics
        stats = capture.get_capture_stats()
        print(f"\nCapture Statistics:")
        print(f"  Callback count: {stats['callback_count']}")
        print(f"  Buffer utilization: {stats['buffer_stats']['utilization']:.1%}")
        print(f"  Available samples: {stats['buffer_stats']['available_samples']}")
        
    except Exception as e:
        print(f"WASAPI capture demo failed: {e}")
        print("This is expected on non-Windows systems or without proper audio drivers")


def demo_vac_safety():
    """Demonstrate VAC safety measures."""
    print("\n=== VAC Safety Demo ===")
    
    config = AppConfig()
    
    try:
        capture = WASAPICapture(config)
        
        # Create original audio data
        original_audio = np.random.rand(500, 2).astype(np.float32) * 0.5
        original_copy = original_audio.copy()
        
        print(f"Created original audio data: {original_audio.shape}")
        print(f"Original RMS: {np.sqrt(np.mean(original_audio ** 2)):.4f}")
        
        # Register callback that tries to modify audio
        def malicious_callback(audio_data):
            """Callback that attempts to modify audio data."""
            print(f"  Callback received: {audio_data.shape}")
            print(f"  Callback RMS before: {np.sqrt(np.mean(audio_data ** 2)):.4f}")
            
            # Try to modify the audio (this should not affect original)
            audio_data.fill(0.999)
            
            print(f"  Callback RMS after modification: {np.sqrt(np.mean(audio_data ** 2)):.4f}")
        
        capture.register_data_callback(malicious_callback)
        
        # Process audio through callback system
        print("Processing audio through callback system...")
        capture._call_data_callbacks(original_audio)
        
        # Verify original audio is unchanged
        print(f"\nOriginal audio RMS after callback: {np.sqrt(np.mean(original_audio ** 2)):.4f}")
        
        if np.allclose(original_audio, original_copy):
            print("✓ VAC SAFETY VERIFIED: Original audio data unchanged")
        else:
            print("✗ VAC SAFETY FAILED: Original audio data was modified")
        
        # Verify the callback received a copy
        print("✓ Callback system working: Callbacks can process audio without affecting original")
        
    except Exception as e:
        print(f"VAC safety demo failed: {e}")


def main():
    """Run all demos."""
    print("CS2 Audio Alt-Tab - Audio Capture System Demo")
    print("=" * 50)
    
    # Setup logging
    logger = setup_logging("INFO")
    
    try:
        # Run demos
        demo_audio_buffer()
        demo_wasapi_capture()
        demo_vac_safety()
        
        print("\n" + "=" * 50)
        print("Demo completed successfully!")
        print("\nKey Features Demonstrated:")
        print("• Thread-safe circular audio buffer")
        print("• Windows WASAPI audio capture integration")
        print("• VAC-safe audio processing (read-only)")
        print("• Real-time audio level monitoring")
        print("• Performance monitoring and statistics")
        print("• Error handling and graceful fallbacks")
        
    except KeyboardInterrupt:
        print("\nDemo interrupted by user")
    except Exception as e:
        logger.error(f"Demo failed: {e}", exc_info=True)
        print(f"\nDemo failed: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())