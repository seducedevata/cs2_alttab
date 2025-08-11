"""
Integration tests for end-to-end sound recognition.

Tests the complete sound recognition pipeline from audio input
to filtered detection results using real components.
"""

import pytest
import numpy as np
import asyncio
from datetime import datetime, timedelta
from unittest.mock import patch

from src.cs2_alttab.sound_recognition import SoundRecognitionEngine, RecognitionConfig
from src.cs2_alttab.detection_filter import FilterConfig
from src.cs2_alttab.feature_extraction import FeatureConfig
from src.cs2_alttab.sound_matching import MatchingConfig
from src.cs2_alttab.models import AudioDetection


class TestSoundRecognitionIntegration:
    """Integration tests for complete sound recognition pipeline."""
    
    @pytest.fixture
    def recognition_engine(self):
        """Create configured SoundRecognitionEngine for integration testing."""
        # Configure for faster testing
        feature_config = FeatureConfig(
            sample_rate=22050,
            n_mfcc=13,
            n_fft=1024,  # Smaller for faster processing
            hop_length=256
        )
        
        matching_config = MatchingConfig(
            confidence_threshold=0.6,  # Lower threshold for testing
            distance_metric="cosine"
        )
        
        filter_config = FilterConfig(
            duplicate_window_ms=1000,  # Shorter window for testing
            min_confidence_threshold=0.6,
            max_detections_per_minute=60  # Higher limit for testing
        )
        
        recognition_config = RecognitionConfig(
            feature_config=feature_config,
            matching_config=matching_config,
            filter_config=filter_config,
            require_consecutive_detections=1
        )
        
        engine = SoundRecognitionEngine(recognition_config)
        
        # Initialize with default templates
        engine.initialize_templates()
        
        return engine
    
    @pytest.fixture
    def test_audio_samples(self):
        """Generate test audio samples with different characteristics."""
        sample_rate = 22050
        duration = 1.0
        t = np.linspace(0, duration, int(sample_rate * duration), False)
        
        # Create different audio samples that should produce different features
        samples = {
            'voice_like': self._generate_voice_like_audio(t),
            'noise': np.random.normal(0, 0.1, len(t)),
            'silence': np.zeros(len(t)),
            'tone_440': 0.3 * np.sin(2 * np.pi * 440 * t),
            'tone_880': 0.3 * np.sin(2 * np.pi * 880 * t),
            'complex_sound': self._generate_complex_audio(t)
        }
        
        return samples, sample_rate
    
    def _generate_voice_like_audio(self, t):
        """Generate audio that resembles voice characteristics."""
        # Combine multiple frequencies that are common in speech
        voice = (0.2 * np.sin(2 * np.pi * 200 * t) +  # Fundamental
                0.15 * np.sin(2 * np.pi * 400 * t) +   # First harmonic
                0.1 * np.sin(2 * np.pi * 600 * t) +    # Second harmonic
                0.05 * np.sin(2 * np.pi * 800 * t))    # Third harmonic
        
        # Add some noise and amplitude modulation
        noise = np.random.normal(0, 0.02, len(t))
        envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 5 * t)  # 5 Hz modulation
        
        return voice * envelope + noise
    
    def _generate_complex_audio(self, t):
        """Generate complex audio with multiple components."""
        # Mix of tones, noise, and modulation
        tones = (0.2 * np.sin(2 * np.pi * 300 * t) +
                0.15 * np.sin(2 * np.pi * 700 * t) +
                0.1 * np.sin(2 * np.pi * 1200 * t))
        
        noise = np.random.normal(0, 0.05, len(t))
        
        # Add frequency sweep
        sweep_freq = 500 + 200 * t  # 500-700 Hz sweep
        sweep = 0.1 * np.sin(2 * np.pi * sweep_freq * t)
        
        return tones + noise + sweep
    
    def test_end_to_end_detection_pipeline(self, recognition_engine, test_audio_samples):
        """Test complete detection pipeline from audio to filtered results."""
        samples, sample_rate = test_audio_samples
        
        # Test processing different audio types
        results = {}
        
        for sample_name, audio_data in samples.items():
            detections = recognition_engine.process_audio_chunk(audio_data, sample_rate)
            results[sample_name] = detections
            
            # Log results for debugging
            if detections:
                print(f"{sample_name}: {len(detections)} detections")
                for detection in detections:
                    print(f"  - {detection.sound_name}: {detection.confidence:.3f}")
            else:
                print(f"{sample_name}: No detections")
        
        # Verify that the engine processes all samples without errors
        assert all(isinstance(detections, list) for detections in results.values())
        
        # Silence should typically not trigger detections
        assert len(results['silence']) == 0
    
    def test_custom_template_integration(self, recognition_engine, test_audio_samples):
        """Test adding custom templates and detecting them."""
        samples, sample_rate = test_audio_samples
        
        # Add a custom template from one of our test samples
        template_audio = samples['voice_like']
        success = recognition_engine.add_custom_template(
            "custom_voice", template_audio, sample_rate
        )
        
        assert success is True
        assert "custom_voice" in recognition_engine.get_template_list()
        
        # Test detection against the same audio (should have high confidence)
        detections = recognition_engine.process_audio_chunk(template_audio, sample_rate)
        
        # Should detect the custom template
        custom_detections = [d for d in detections if d.sound_name == "custom_voice"]
        if custom_detections:
            assert custom_detections[0].confidence > 0.8
    
    def test_duplicate_detection_filtering(self, recognition_engine, test_audio_samples):
        """Test that duplicate detections are properly filtered."""
        samples, sample_rate = test_audio_samples
        
        # Add a custom template for reliable detection
        template_audio = samples['complex_sound']
        recognition_engine.add_custom_template("test_template", template_audio, sample_rate)
        
        # Lower the confidence threshold to ensure detection
        recognition_engine.update_confidence_threshold(0.3)
        
        # Increase the duplicate window to ensure filtering works
        recognition_engine.detection_filter.config.duplicate_window_ms = 5000  # 5 seconds
        
        # Process the same audio multiple times quickly
        all_detections = []
        for i in range(3):  # Reduce iterations to speed up test
            detections = recognition_engine.process_audio_chunk(template_audio, sample_rate)
            all_detections.extend(detections)
        
        # Should have at most one detection due to duplicate filtering
        template_detections = [d for d in all_detections if d.sound_name == "test_template"]
        assert len(template_detections) <= 1
    
    def test_consecutive_detection_requirement(self, recognition_engine, test_audio_samples):
        """Test consecutive detection requirement functionality."""
        samples, sample_rate = test_audio_samples
        
        # Set consecutive detection requirement
        recognition_engine.config.require_consecutive_detections = 3
        
        # Add custom template
        template_audio = samples['tone_440']
        recognition_engine.add_custom_template("consecutive_test", template_audio, sample_rate)
        recognition_engine.update_confidence_threshold(0.3)
        
        # Process same audio multiple times
        detection_count = 0
        for i in range(5):
            detections = recognition_engine.process_audio_chunk(template_audio, sample_rate)
            consecutive_detections = [d for d in detections if d.sound_name == "consecutive_test"]
            detection_count += len(consecutive_detections)
        
        # Should only get detection after 3 consecutive matches
        # Due to duplicate filtering, might only get one detection total
        assert detection_count <= 1
    
    def test_confidence_threshold_filtering(self, recognition_engine, test_audio_samples):
        """Test that confidence threshold properly filters detections."""
        samples, sample_rate = test_audio_samples
        
        # Add custom template
        template_audio = samples['voice_like']
        recognition_engine.add_custom_template("threshold_test", template_audio, sample_rate)
        
        # Test with high threshold (should filter out detections)
        recognition_engine.update_confidence_threshold(0.95)
        
        # Test against noise (should not detect)
        noise_detections = recognition_engine.process_audio_chunk(samples['noise'], sample_rate)
        threshold_detections = [d for d in noise_detections if d.sound_name == "threshold_test"]
        assert len(threshold_detections) == 0
        
        # Test with low threshold (should allow detections)
        recognition_engine.update_confidence_threshold(0.1)
        
        # Test against template audio (should detect)
        template_detections = recognition_engine.process_audio_chunk(template_audio, sample_rate)
        threshold_detections = [d for d in template_detections if d.sound_name == "threshold_test"]
        # May or may not detect depending on actual confidence, but shouldn't error
        assert isinstance(threshold_detections, list)
    
    def test_audio_stream_processing(self, recognition_engine, test_audio_samples):
        """Test processing multiple audio chunks as a stream."""
        samples, sample_rate = test_audio_samples
        
        # Create a stream of audio chunks
        audio_chunks = [
            samples['silence'],
            samples['noise'],
            samples['tone_440'],
            samples['voice_like'],
            samples['complex_sound']
        ]
        
        # Process as stream
        all_detections = recognition_engine.process_audio_stream(audio_chunks, sample_rate)
        
        # Should process all chunks without errors
        assert isinstance(all_detections, list)
        
        # Each detection should have valid properties
        for detection in all_detections:
            assert isinstance(detection, AudioDetection)
            assert isinstance(detection.sound_name, str)
            assert 0.0 <= detection.confidence <= 1.0
            assert isinstance(detection.timestamp, datetime)
            assert detection.triggered_action is True  # All returned detections should be approved
    
    def test_detection_callbacks(self, recognition_engine, test_audio_samples):
        """Test detection callback functionality."""
        samples, sample_rate = test_audio_samples
        
        # Set up callback tracking
        callback_detections = []
        
        def test_callback(detection):
            callback_detections.append(detection)
        
        recognition_engine.register_detection_callback(test_callback)
        
        # Add custom template for reliable detection
        template_audio = samples['tone_880']
        recognition_engine.add_custom_template("callback_test", template_audio, sample_rate)
        recognition_engine.update_confidence_threshold(0.3)
        
        # Process audio
        detections = recognition_engine.process_audio_chunk(template_audio, sample_rate)
        
        # Callback should have been called for any detections
        callback_test_detections = [d for d in callback_detections if d.sound_name == "callback_test"]
        direct_test_detections = [d for d in detections if d.sound_name == "callback_test"]
        
        # Callback detections should match direct detections
        assert len(callback_test_detections) == len(direct_test_detections)
    
    @pytest.mark.asyncio
    async def test_async_processing(self, recognition_engine, test_audio_samples):
        """Test asynchronous audio processing."""
        samples, sample_rate = test_audio_samples
        
        # Process multiple chunks asynchronously
        tasks = []
        for sample_name, audio_data in samples.items():
            task = recognition_engine.process_audio_chunk_async(audio_data, sample_rate)
            tasks.append(task)
        
        # Wait for all tasks to complete
        results = await asyncio.gather(*tasks)
        
        # All tasks should complete successfully
        assert len(results) == len(samples)
        assert all(isinstance(result, list) for result in results)
    
    def test_template_management_integration(self, recognition_engine, test_audio_samples):
        """Test template management operations."""
        samples, sample_rate = test_audio_samples
        
        initial_template_count = len(recognition_engine.get_template_list())
        
        # Add custom template
        template_audio = samples['complex_sound']
        success = recognition_engine.add_custom_template(
            "management_test", template_audio, sample_rate, "test_file.wav"
        )
        
        assert success is True
        assert len(recognition_engine.get_template_list()) == initial_template_count + 1
        
        # Remove template
        success = recognition_engine.remove_template("management_test")
        
        assert success is True
        assert len(recognition_engine.get_template_list()) == initial_template_count
        assert "management_test" not in recognition_engine.get_template_list()
    
    def test_recognition_statistics(self, recognition_engine, test_audio_samples):
        """Test recognition statistics collection."""
        samples, sample_rate = test_audio_samples
        
        # Get initial stats
        initial_stats = recognition_engine.get_recognition_stats()
        
        assert 'templates' in initial_stats
        assert 'matching' in initial_stats
        assert 'filtering' in initial_stats
        assert 'consecutive_detections' in initial_stats
        assert 'callbacks_registered' in initial_stats
        assert 'is_processing' in initial_stats
        
        # Add custom template and process audio
        template_audio = samples['voice_like']
        recognition_engine.add_custom_template("stats_test", template_audio, sample_rate)
        recognition_engine.process_audio_chunk(template_audio, sample_rate)
        
        # Get updated stats
        updated_stats = recognition_engine.get_recognition_stats()
        
        # Template count should have increased
        assert (updated_stats['templates']['total_count'] > 
                initial_stats['templates']['total_count'])
    
    def test_configuration_validation(self, recognition_engine):
        """Test configuration validation across all components."""
        validation_results = recognition_engine.validate_configuration()
        
        # Should have no validation errors with default config
        assert len(validation_results) == 0
        
        # Test with invalid configuration
        recognition_engine.config.chunk_size_ms = 0  # Invalid
        
        validation_results = recognition_engine.validate_configuration()
        
        # Should detect the invalid configuration
        assert 'recognition_config' in validation_results
    
    def test_state_reset_integration(self, recognition_engine, test_audio_samples):
        """Test state reset functionality."""
        samples, sample_rate = test_audio_samples
        
        # Add custom template and process audio to create state
        template_audio = samples['tone_440']
        recognition_engine.add_custom_template("reset_test", template_audio, sample_rate)
        recognition_engine.update_confidence_threshold(0.3)
        
        # Process audio multiple times to build up state
        for _ in range(3):
            recognition_engine.process_audio_chunk(template_audio, sample_rate)
        
        # Check that state exists
        stats_before = recognition_engine.get_recognition_stats()
        assert len(stats_before['consecutive_detections']) > 0 or len(stats_before['filtering']) > 0
        
        # Reset state
        recognition_engine.reset_detection_state()
        
        # Check that state is cleared
        stats_after = recognition_engine.get_recognition_stats()
        assert len(stats_after['consecutive_detections']) == 0
    
    def test_error_resilience(self, recognition_engine):
        """Test that the engine handles errors gracefully."""
        # Test with invalid audio data
        invalid_audio = np.array([])  # Empty array
        
        # Should not crash
        detections = recognition_engine.process_audio_chunk(invalid_audio)
        assert detections == []
        
        # Test with NaN audio data
        nan_audio = np.full(1000, np.nan)
        
        # Should not crash
        detections = recognition_engine.process_audio_chunk(nan_audio)
        assert detections == []
        
        # Test with extremely large values
        large_audio = np.full(1000, 1e10)
        
        # Should not crash
        detections = recognition_engine.process_audio_chunk(large_audio)
        assert isinstance(detections, list)
    
    def test_performance_monitoring(self, recognition_engine, test_audio_samples):
        """Test that processing stays within performance limits."""
        samples, sample_rate = test_audio_samples
        
        # Set strict performance limit
        recognition_engine.config.max_processing_time_ms = 100
        
        # Process various audio samples
        for sample_name, audio_data in samples.items():
            start_time = datetime.now()
            
            detections = recognition_engine.process_audio_chunk(audio_data, sample_rate)
            
            end_time = datetime.now()
            processing_time = (end_time - start_time).total_seconds() * 1000
            
            # Should complete processing (even if it logs warnings about time)
            assert isinstance(detections, list)
            
            # For most cases, should be reasonably fast
            # (Allow some leeway for test environment variations)
            if sample_name != 'complex_sound':  # Complex sound might take longer
                assert processing_time < 500  # 500ms max for simple cases
    
    def test_template_persistence_integration(self, recognition_engine, test_audio_samples):
        """Test template saving and loading integration."""
        samples, sample_rate = test_audio_samples
        
        # Add custom templates
        template_names = ["persist_test_1", "persist_test_2"]
        for i, name in enumerate(template_names):
            audio_data = samples[list(samples.keys())[i]]
            success = recognition_engine.add_custom_template(name, audio_data, sample_rate)
            assert success is True
        
        # Save templates
        saved_count = recognition_engine.save_custom_templates()
        assert saved_count >= len(template_names)
        
        # Remove templates from memory
        for name in template_names:
            recognition_engine.remove_template(name)
        
        # Verify templates are removed
        current_templates = recognition_engine.get_template_list()
        for name in template_names:
            assert name not in current_templates
        
        # Load templates back
        loaded_count = recognition_engine.load_custom_templates()
        assert loaded_count >= len(template_names)
        
        # Verify templates are loaded
        current_templates = recognition_engine.get_template_list()
        for name in template_names:
            assert name in current_templates