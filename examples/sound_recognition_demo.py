#!/usr/bin/env python3
"""
Sound Recognition Engine Demo

This script demonstrates the sound recognition engine with detection filtering
for the CS2 Audio Alt-Tab system. It shows how to:

1. Initialize the recognition engine with default templates
2. Add custom templates
3. Process audio chunks with filtering
4. Handle detection callbacks
"""

import numpy as np
import time
from datetime import datetime

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.cs2_alttab.sound_recognition import SoundRecognitionEngine, RecognitionConfig
from src.cs2_alttab.detection_filter import FilterConfig
from src.cs2_alttab.feature_extraction import FeatureConfig
from src.cs2_alttab.sound_matching import MatchingConfig


def generate_test_audio(frequency: float, duration: float, sample_rate: int = 22050) -> np.ndarray:
    """Generate test audio signal with specified frequency."""
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    # Create a more complex signal that resembles voice
    signal = (0.3 * np.sin(2 * np.pi * frequency * t) +
              0.2 * np.sin(2 * np.pi * frequency * 2 * t) +
              0.1 * np.sin(2 * np.pi * frequency * 3 * t))
    
    # Add some noise and envelope
    noise = np.random.normal(0, 0.02, len(t))
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 2 * t)  # 2 Hz modulation
    
    return signal * envelope + noise


def detection_callback(detection):
    """Callback function for handling detections."""
    print(f"🔊 DETECTION: '{detection.sound_name}' "
          f"(confidence: {detection.confidence:.3f}, "
          f"triggered: {detection.triggered_action})")


def main():
    """Main demonstration function."""
    print("🎵 CS2 Sound Recognition Engine Demo")
    print("=" * 50)
    
    # Configure the recognition engine for demo
    feature_config = FeatureConfig(
        sample_rate=22050,
        n_mfcc=13,
        n_fft=1024,
        hop_length=256
    )
    
    matching_config = MatchingConfig(
        confidence_threshold=0.6,
        distance_metric="cosine"
    )
    
    filter_config = FilterConfig(
        duplicate_window_ms=2000,
        min_confidence_threshold=0.6,
        max_detections_per_minute=30,
        enable_confidence_boost=True
    )
    
    recognition_config = RecognitionConfig(
        feature_config=feature_config,
        matching_config=matching_config,
        filter_config=filter_config,
        require_consecutive_detections=1
    )
    
    # Initialize the recognition engine
    print("🔧 Initializing recognition engine...")
    engine = SoundRecognitionEngine(recognition_config)
    
    # Initialize with default CS2 templates
    print("📚 Loading default CS2 templates...")
    if engine.initialize_templates():
        print(f"✅ Loaded {len(engine.get_template_list())} default templates")
        for template_name in engine.get_template_list():
            print(f"   - {template_name}")
    else:
        print("❌ Failed to load default templates")
        return
    
    # Register detection callback
    engine.register_detection_callback(detection_callback)
    
    # Add some custom templates
    print("\n🎨 Adding custom templates...")
    
    # Create different test audio samples
    test_samples = {
        "custom_voice_1": generate_test_audio(300, 1.5),  # Low voice-like frequency
        "custom_voice_2": generate_test_audio(500, 1.2),  # Mid voice-like frequency
        "custom_beep": generate_test_audio(1000, 0.8),    # Higher beep-like sound
    }
    
    for name, audio_data in test_samples.items():
        if engine.add_custom_template(name, audio_data, 22050):
            print(f"✅ Added custom template: {name}")
        else:
            print(f"❌ Failed to add custom template: {name}")
    
    print(f"\n📊 Total templates loaded: {len(engine.get_template_list())}")
    
    # Demonstrate audio processing
    print("\n🎯 Testing audio processing...")
    
    # Test 1: Process audio that should match a custom template
    print("\n--- Test 1: Matching audio ---")
    test_audio = test_samples["custom_voice_1"]
    detections = engine.process_audio_chunk(test_audio, 22050)
    
    if detections:
        print(f"✅ Found {len(detections)} detection(s)")
    else:
        print("ℹ️  No detections found")
    
    # Test 2: Process noise (should not detect)
    print("\n--- Test 2: Noise audio ---")
    noise_audio = np.random.normal(0, 0.1, 22050)
    detections = engine.process_audio_chunk(noise_audio, 22050)
    
    if detections:
        print(f"⚠️  Unexpected detection in noise: {len(detections)} detection(s)")
    else:
        print("✅ No false positives in noise")
    
    # Test 3: Demonstrate duplicate filtering
    print("\n--- Test 3: Duplicate detection filtering ---")
    print("Processing same audio multiple times quickly...")
    
    all_detections = []
    for i in range(3):
        print(f"  Processing attempt {i+1}...")
        detections = engine.process_audio_chunk(test_samples["custom_voice_2"], 22050)
        all_detections.extend(detections)
        time.sleep(0.1)  # Small delay
    
    print(f"✅ Total detections after 3 attempts: {len(all_detections)}")
    print("   (Should be 1 or fewer due to duplicate filtering)")
    
    # Test 4: Show confidence threshold filtering
    print("\n--- Test 4: Confidence threshold filtering ---")
    
    # Lower threshold - should detect more
    print("Setting low confidence threshold (0.3)...")
    engine.update_confidence_threshold(0.3)
    detections_low = engine.process_audio_chunk(noise_audio, 22050)
    
    # Higher threshold - should detect less
    print("Setting high confidence threshold (0.9)...")
    engine.update_confidence_threshold(0.9)
    detections_high = engine.process_audio_chunk(noise_audio, 22050)
    
    print(f"Low threshold detections: {len(detections_low)}")
    print(f"High threshold detections: {len(detections_high)}")
    
    # Show statistics
    print("\n📈 Recognition Engine Statistics:")
    stats = engine.get_recognition_stats()
    
    print(f"Templates: {stats['templates']['total_count']} total")
    print(f"  - Default: {stats['templates']['default_templates']}")
    print(f"  - Custom: {stats['templates']['custom_templates']}")
    
    print(f"Matching: {stats['matching']['template_count']} templates loaded")
    print(f"  - Confidence threshold: {stats['matching']['confidence_threshold']}")
    print(f"  - Distance metric: {stats['matching']['distance_metric']}")
    
    print(f"Filtering: {stats['filtering']['total_detections']} recent detections")
    print(f"  - Triggered actions: {stats['filtering']['triggered_actions']}")
    print(f"  - Filtered out: {stats['filtering']['filtered_detections']}")
    
    print(f"Callbacks: {stats['callbacks_registered']} registered")
    
    # Test 5: Demonstrate async processing
    print("\n--- Test 5: Async processing ---")
    import asyncio
    
    async def async_test():
        print("Processing audio asynchronously...")
        detections = await engine.process_audio_chunk_async(test_samples["custom_beep"], 22050)
        print(f"✅ Async processing completed: {len(detections)} detection(s)")
    
    asyncio.run(async_test())
    
    # Cleanup
    print("\n🧹 Cleaning up...")
    engine.reset_detection_state()
    print("✅ Detection state reset")
    
    print("\n🎉 Demo completed successfully!")
    print("\nThe sound recognition engine demonstrated:")
    print("  ✅ Template loading and management")
    print("  ✅ Audio processing with feature extraction")
    print("  ✅ Template matching with confidence scoring")
    print("  ✅ Duplicate detection filtering")
    print("  ✅ Confidence threshold filtering")
    print("  ✅ Detection callbacks")
    print("  ✅ Asynchronous processing")
    print("  ✅ Statistics and monitoring")


if __name__ == "__main__":
    main()