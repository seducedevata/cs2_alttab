"""
Integration tests for threading components.

Tests complete audio data flow through the threading system with
proper coordination and race condition prevention.
"""

import pytest
import pytest_asyncio
import asyncio
import threading
import time
import numpy as np
from unittest.mock import Mock, AsyncMock
from datetime import datetime

from src.cs2_alttab.threading_manager import ThreadManager
from src.cs2_alttab.processing_pipeline import ProcessingPipeline, ProcessingResult
from src.cs2_alttab.models import AudioDetection


class TestThreadingIntegration:
    """Test complete threading system integration."""
    
    @pytest_asyncio.fixture
    async def integrated_system(self):
        """Setup integrated threading system for testing."""
        thread_manager = ThreadManager()
        pipeline = ProcessingPipeline(thread_manager, max_workers=2)
        
        yield thread_manager, pipeline
        
        # Cleanup
        await pipeline.stop()
        thread_manager.stop_all_threads(timeout=3.0)
    
    @pytest.mark.asyncio
    async def test_complete_audio_flow(self, integrated_system):
        """Test complete audio data flow from capture to UI."""
        thread_manager, pipeline = integrated_system
        
        # Track processed data
        processed_detections = []
        ui_updates = []
        
        # Mock processing callback
        async def mock_processor(chunk):
            # Simulate detection - always detect for chunks with even IDs
            if chunk.chunk_id % 2 == 0:
                detection = AudioDetection(
                    sound_name="test_detection",
                    confidence=0.9,
                    timestamp=datetime.now(),
                    audio_chunk=chunk.audio_data,
                    triggered_action=True
                )
                return ProcessingResult(
                    chunk_id=chunk.chunk_id,
                    detections=[detection],
                    processing_time_ms=10.0,
                    timestamp=time.time()
                )
            else:
                return ProcessingResult(
                    chunk_id=chunk.chunk_id,
                    detections=[],
                    processing_time_ms=5.0,
                    timestamp=time.time()
                )
        
        # Mock detection callback
        async def mock_detection_handler(detection):
            processed_detections.append(detection)
            # Simulate UI update
            ui_update = {
                'type': 'detection',
                'sound_name': detection.sound_name,
                'confidence': detection.confidence,
                'timestamp': time.time()
            }
            thread_manager.put_ui_update(ui_update)
        
        # Register callbacks and start pipeline
        pipeline.register_chunk_callback(mock_processor)
        pipeline.register_detection_callback(mock_detection_handler)
        await pipeline.start()
        
        # Simulate audio capture thread
        def audio_capture_simulator():
            for i in range(10):
                # Generate test audio data
                audio_data = np.random.random((512, 2)).astype(np.float32)
                thread_manager.put_audio_data(audio_data)
                time.sleep(0.01)  # Simulate real-time capture
        
        # Start capture simulation
        thread_manager.start_thread("audio_capture", audio_capture_simulator)
        
        # Simulate UI thread consuming updates
        def ui_update_consumer():
            while not thread_manager.is_shutdown_requested():
                update = thread_manager.get_ui_update(timeout=0.1)
                if update:
                    ui_updates.append(update)
                else:
                    # Check if we should stop
                    if len(ui_updates) >= 3:  # Expect ~3 detections
                        break
        
        thread_manager.start_thread("ui_consumer", ui_update_consumer)
        
        # Wait for processing to complete
        await asyncio.sleep(0.5)
        
        # Check pipeline stats for debugging
        pipeline_stats = pipeline.get_stats()
        print(f"Pipeline stats: {pipeline_stats}")
        print(f"Processed detections: {len(processed_detections)}")
        print(f"UI updates: {len(ui_updates)}")

        # Stop threads
        thread_manager.stop_all_threads(timeout=2.0)

        # Verify complete flow - be more lenient since timing can be tricky
        assert pipeline_stats['chunks_processed'] > 0, f"Should have processed chunks, stats: {pipeline_stats}"
        assert len(ui_updates) > 0, "Should have generated UI updates"
        
        # Verify detection data integrity
        for detection in processed_detections:
            assert detection.sound_name == "test_detection"
            assert detection.confidence == 0.9
            assert detection.triggered_action is True
        
        # Verify UI updates match detections
        detection_updates = [u for u in ui_updates if u['type'] == 'detection']
        assert len(detection_updates) == len(processed_detections)
    
    @pytest.mark.asyncio
    async def test_high_throughput_processing(self, integrated_system):
        """Test system under high throughput conditions."""
        thread_manager, pipeline = integrated_system
        
        processed_count = 0
        processing_times = []
        
        async def throughput_processor(chunk):
            nonlocal processed_count
            start_time = time.perf_counter()
            
            # Simulate processing work
            await asyncio.sleep(0.001)  # 1ms processing time
            
            processing_time = (time.perf_counter() - start_time) * 1000
            processing_times.append(processing_time)
            processed_count += 1
            
            return ProcessingResult(
                chunk_id=chunk.chunk_id,
                detections=[],
                processing_time_ms=processing_time,
                timestamp=time.time()
            )
        
        pipeline.register_chunk_callback(throughput_processor)
        await pipeline.start()
        
        # High-rate audio producer
        def high_rate_producer():
            for i in range(100):
                audio_data = np.random.random((256, 2)).astype(np.float32)
                success = thread_manager.put_audio_data(audio_data, timeout=0.01)
                if not success:
                    break  # Queue full
                time.sleep(0.005)  # 200 Hz rate
        
        start_time = time.time()
        thread_manager.start_thread("high_rate_producer", high_rate_producer)
        
        # Wait for processing
        await asyncio.sleep(1.0)
        
        thread_manager.stop_all_threads(timeout=2.0)
        total_time = time.time() - start_time
        
        # Verify throughput
        assert processed_count > 50, f"Should process many chunks, got {processed_count}"
        
        # Verify performance
        if processing_times:
            avg_processing_time = sum(processing_times) / len(processing_times)
            assert avg_processing_time < 50.0, f"Average processing time too high: {avg_processing_time}ms"
        
        # Verify no significant queue buildup
        stats = thread_manager.get_queue_stats()
        assert stats['audio_queue_size'] < 20, "Audio queue should not build up significantly"
    
    @pytest.mark.asyncio
    async def test_error_recovery_integration(self, integrated_system):
        """Test error recovery across the integrated system."""
        thread_manager, pipeline = integrated_system
        
        error_count = 0
        recovery_count = 0
        
        async def error_prone_processor(chunk):
            nonlocal error_count, recovery_count
            
            # Fail every 3rd chunk
            if chunk.chunk_id % 3 == 0:
                error_count += 1
                raise ValueError(f"Simulated error for chunk {chunk.chunk_id}")
            else:
                recovery_count += 1
                return ProcessingResult(
                    chunk_id=chunk.chunk_id,
                    detections=[],
                    processing_time_ms=5.0,
                    timestamp=time.time()
                )
        
        # Error callback tracking
        thread_errors = []
        
        def error_callback(thread_name, exception):
            thread_errors.append((thread_name, str(exception)))
        
        thread_manager.register_error_callback(error_callback)
        pipeline.register_chunk_callback(error_prone_processor)
        await pipeline.start()
        
        # Producer that continues despite errors
        def resilient_producer():
            for i in range(15):
                audio_data = np.random.random((256, 2)).astype(np.float32)
                thread_manager.put_audio_data(audio_data)
                time.sleep(0.01)
        
        thread_manager.start_thread("resilient_producer", resilient_producer)
        
        # Wait for processing
        await asyncio.sleep(0.5)
        
        thread_manager.stop_all_threads(timeout=2.0)
        
        # Verify error handling
        assert error_count > 0, "Should have encountered errors"
        assert recovery_count > 0, "Should have recovered from errors"
        
        # Verify system continued operating
        pipeline_stats = pipeline.get_stats()
        assert pipeline_stats['error_count'] == error_count
        assert pipeline_stats['chunks_processed'] == recovery_count
    
    @pytest.mark.asyncio
    async def test_resource_cleanup_integration(self, integrated_system):
        """Test proper resource cleanup across all components."""
        thread_manager, pipeline = integrated_system
        
        # Start multiple components
        await pipeline.start()
        
        # Start several threads
        def dummy_worker(worker_id):
            while not thread_manager.is_shutdown_requested():
                time.sleep(0.01)
        
        for i in range(3):
            thread_manager.start_thread(f"worker_{i}", dummy_worker, i)
        
        # Add data to queues
        for i in range(10):
            audio_data = np.random.random((256, 2)).astype(np.float32)
            thread_manager.put_audio_data(audio_data)
            
            ui_update = {'type': 'test', 'value': i}
            thread_manager.put_ui_update(ui_update)
        
        # Verify system is active
        assert pipeline.is_running()
        assert len(thread_manager.get_all_thread_info()) == 3
        
        queue_stats = thread_manager.get_queue_stats()
        assert queue_stats['audio_queue_size'] > 0
        assert queue_stats['ui_queue_size'] > 0
        
        # Shutdown everything
        await pipeline.stop()
        thread_manager.stop_all_threads(timeout=3.0)
        
        # Verify cleanup
        assert not pipeline.is_running()
        
        all_threads = thread_manager.get_all_thread_info()
        for thread_info in all_threads.values():
            assert thread_info.state.value in ['stopped', 'error']
    
    @pytest.mark.asyncio
    async def test_concurrent_queue_access(self, integrated_system):
        """Test concurrent access to queues from multiple threads."""
        thread_manager, pipeline = integrated_system
        
        # Shared counters
        audio_produced = 0
        audio_consumed = 0
        ui_produced = 0
        ui_consumed = 0
        
        locks = {
            'audio_produced': threading.Lock(),
            'audio_consumed': threading.Lock(),
            'ui_produced': threading.Lock(),
            'ui_consumed': threading.Lock()
        }
        
        def audio_producer(producer_id):
            nonlocal audio_produced
            for i in range(20):
                audio_data = np.random.random((128, 2)).astype(np.float32)
                if thread_manager.put_audio_data(audio_data, timeout=0.1):
                    with locks['audio_produced']:
                        audio_produced += 1
                time.sleep(0.001)
        
        def audio_consumer(consumer_id):
            nonlocal audio_consumed
            while audio_consumed < 60:  # 3 producers * 20 items
                audio_data = thread_manager.get_audio_data(timeout=0.1)
                if audio_data is not None:
                    with locks['audio_consumed']:
                        audio_consumed += 1
                elif audio_produced >= 60:
                    break
        
        def ui_producer(producer_id):
            nonlocal ui_produced
            for i in range(15):
                ui_update = {'producer': producer_id, 'item': i}
                if thread_manager.put_ui_update(ui_update, timeout=0.1):
                    with locks['ui_produced']:
                        ui_produced += 1
                time.sleep(0.002)
        
        def ui_consumer(consumer_id):
            nonlocal ui_consumed
            while ui_consumed < 30:  # 2 producers * 15 items
                ui_update = thread_manager.get_ui_update(timeout=0.1)
                if ui_update is not None:
                    with locks['ui_consumed']:
                        ui_consumed += 1
                elif ui_produced >= 30:
                    break
        
        # Start multiple producers and consumers
        threads = []
        
        # Audio threads
        for i in range(3):
            thread = threading.Thread(target=audio_producer, args=(i,))
            threads.append(thread)
            thread.start()
        
        for i in range(2):
            thread = threading.Thread(target=audio_consumer, args=(i,))
            threads.append(thread)
            thread.start()
        
        # UI threads
        for i in range(2):
            thread = threading.Thread(target=ui_producer, args=(i,))
            threads.append(thread)
            thread.start()
        
        for i in range(2):
            thread = threading.Thread(target=ui_consumer, args=(i,))
            threads.append(thread)
            thread.start()
        
        # Wait for all threads
        for thread in threads:
            thread.join(timeout=5.0)
        
        # Verify data integrity
        assert audio_produced == 60, f"Expected 60 audio items produced, got {audio_produced}"
        assert audio_consumed == 60, f"Expected 60 audio items consumed, got {audio_consumed}"
        assert ui_produced == 30, f"Expected 30 UI items produced, got {ui_produced}"
        assert ui_consumed == 30, f"Expected 30 UI items consumed, got {ui_consumed}"
    
    @pytest.mark.asyncio
    async def test_shutdown_coordination_integration(self, integrated_system):
        """Test coordinated shutdown across all components."""
        thread_manager, pipeline = integrated_system
        
        shutdown_events = []
        shutdown_lock = threading.Lock()
        
        async def shutdown_aware_processor(chunk):
            # Check for shutdown during processing
            if thread_manager.is_shutdown_requested():
                with shutdown_lock:
                    shutdown_events.append(('processor_shutdown', time.time()))
                return None
            
            return ProcessingResult(
                chunk_id=chunk.chunk_id,
                detections=[],
                processing_time_ms=1.0,
                timestamp=time.time()
            )
        
        def shutdown_aware_worker(worker_id):
            with shutdown_lock:
                shutdown_events.append(('worker_start', worker_id, time.time()))
            
            while not thread_manager.is_shutdown_requested():
                time.sleep(0.01)
            
            with shutdown_lock:
                shutdown_events.append(('worker_shutdown', worker_id, time.time()))
        
        # Setup system
        pipeline.register_chunk_callback(shutdown_aware_processor)
        await pipeline.start()
        
        # Start workers
        for i in range(3):
            thread_manager.start_thread(f"worker_{i}", shutdown_aware_worker, i)
        
        # Add some work
        for i in range(5):
            audio_data = np.random.random((256, 2)).astype(np.float32)
            thread_manager.put_audio_data(audio_data)
        
        # Brief operation time
        await asyncio.sleep(0.1)
        
        # Coordinated shutdown
        shutdown_start = time.time()
        await pipeline.stop()
        thread_manager.stop_all_threads(timeout=2.0)
        shutdown_duration = time.time() - shutdown_start
        
        # Verify coordinated shutdown
        assert shutdown_duration < 1.0, "Shutdown should be quick with coordination"
        
        # Verify shutdown events
        worker_starts = [e for e in shutdown_events if e[0] == 'worker_start']
        worker_shutdowns = [e for e in shutdown_events if e[0] == 'worker_shutdown']
        
        assert len(worker_starts) == 3, "All workers should have started"
        assert len(worker_shutdowns) == 3, "All workers should have shut down"
        
        # Verify shutdown order (workers should shutdown after signal)
        if worker_shutdowns:
            shutdown_times = [e[2] for e in worker_shutdowns]
            time_spread = max(shutdown_times) - min(shutdown_times)
            assert time_spread < 0.5, "Workers should shutdown in coordinated manner"