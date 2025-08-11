"""
Tests for audio processing pipeline components.

Tests async audio chunk processing, performance monitoring, and
proper coordination with threading system.
"""

import pytest
import pytest_asyncio
import asyncio
import time
import threading
import numpy as np
from unittest.mock import Mock, AsyncMock, patch
from datetime import datetime

from src.cs2_alttab.processing_pipeline import (
    ProcessingPipeline, ProcessingChunk, ProcessingResult, BatchProcessor
)
from src.cs2_alttab.threading_manager import ThreadManager
from src.cs2_alttab.models import AudioDetection


class TestProcessingChunk:
    """Test ProcessingChunk data structure."""
    
    def test_chunk_creation(self):
        """Test creating processing chunks."""
        audio_data = np.random.random((1024, 2)).astype(np.float32)
        timestamp = time.time()
        
        chunk = ProcessingChunk(
            audio_data=audio_data,
            timestamp=timestamp,
            chunk_id=123,
            sample_rate=44100,
            channels=2
        )
        
        assert chunk.chunk_id == 123
        assert chunk.timestamp == timestamp
        assert chunk.sample_rate == 44100
        assert chunk.channels == 2
        np.testing.assert_array_equal(chunk.audio_data, audio_data)


class TestProcessingResult:
    """Test ProcessingResult data structure."""
    
    def test_result_creation(self):
        """Test creating processing results."""
        detection = AudioDetection(
            sound_name="test_sound",
            confidence=0.9,
            timestamp=datetime.now(),
            audio_chunk=np.random.random((512, 2)).astype(np.float32),
            triggered_action=True
        )
        
        result = ProcessingResult(
            chunk_id=456,
            detections=[detection],
            processing_time_ms=25.5,
            timestamp=time.time()
        )
        
        assert result.chunk_id == 456
        assert len(result.detections) == 1
        assert result.detections[0].sound_name == "test_sound"
        assert result.processing_time_ms == 25.5


class TestProcessingPipeline:
    """Test processing pipeline functionality."""
    
    @pytest_asyncio.fixture
    async def pipeline_setup(self):
        """Setup processing pipeline for testing."""
        thread_manager = ThreadManager()
        pipeline = ProcessingPipeline(thread_manager, max_workers=2)
        
        yield thread_manager, pipeline
        
        # Cleanup
        await pipeline.stop()
        thread_manager.stop_all_threads(timeout=2.0)
    
    @pytest.mark.asyncio
    async def test_pipeline_start_stop(self, pipeline_setup):
        """Test starting and stopping the processing pipeline."""
        thread_manager, pipeline = pipeline_setup
        
        # Initially not running
        assert not pipeline.is_running()
        
        # Start pipeline
        assert await pipeline.start()
        assert pipeline.is_running()
        
        # Stop pipeline
        await pipeline.stop()
        assert not pipeline.is_running()
    
    @pytest.mark.asyncio
    async def test_process_audio_chunk(self, pipeline_setup):
        """Test processing individual audio chunks."""
        thread_manager, pipeline = pipeline_setup
        
        # Mock chunk processing callback
        mock_callback = AsyncMock()
        mock_detection = AudioDetection(
            sound_name="mock_sound",
            confidence=0.85,
            timestamp=datetime.now(),
            audio_chunk=np.random.random((256, 2)).astype(np.float32),
            triggered_action=False
        )
        mock_result = ProcessingResult(
            chunk_id=1,
            detections=[mock_detection],
            processing_time_ms=15.0,
            timestamp=time.time()
        )
        mock_callback.return_value = mock_result
        
        # Register callback and start pipeline
        pipeline.register_chunk_callback(mock_callback)
        await pipeline.start()
        
        # Process a chunk
        audio_data = np.random.random((1024, 2)).astype(np.float32)
        result = await pipeline.process_audio_chunk(audio_data, 44100, 2)
        
        # Verify result
        assert result is not None
        assert len(result.detections) == 1
        assert result.detections[0].sound_name == "mock_sound"
        assert result.processing_time_ms > 0
        
        # Verify callback was called
        mock_callback.assert_called_once()
        call_args = mock_callback.call_args[0][0]
        assert isinstance(call_args, ProcessingChunk)
        np.testing.assert_array_equal(call_args.audio_data, audio_data)
    
    @pytest.mark.asyncio
    async def test_detection_callbacks(self, pipeline_setup):
        """Test detection result callbacks."""
        thread_manager, pipeline = pipeline_setup
        
        # Mock callbacks
        detection_callback = AsyncMock()
        chunk_callback = AsyncMock()
        
        mock_detection = AudioDetection(
            sound_name="callback_test",
            confidence=0.95,
            timestamp=datetime.now(),
            audio_chunk=np.random.random((512, 2)).astype(np.float32),
            triggered_action=True
        )
        mock_result = ProcessingResult(
            chunk_id=1,
            detections=[mock_detection],
            processing_time_ms=20.0,
            timestamp=time.time()
        )
        chunk_callback.return_value = mock_result
        
        # Register callbacks
        pipeline.register_chunk_callback(chunk_callback)
        pipeline.register_detection_callback(detection_callback)
        
        await pipeline.start()
        
        # Process chunk
        audio_data = np.random.random((1024, 2)).astype(np.float32)
        await pipeline.process_audio_chunk(audio_data, 44100, 2)
        
        # Verify detection callback was called
        detection_callback.assert_called_once_with(mock_detection)
    
    @pytest.mark.asyncio
    async def test_performance_monitoring(self, pipeline_setup):
        """Test performance monitoring and warnings."""
        thread_manager, pipeline = pipeline_setup
        
        # Mock slow processing callback
        slow_callback = AsyncMock()
        
        async def slow_processing(chunk):
            await asyncio.sleep(0.06)  # 60ms - exceeds 50ms target
            return ProcessingResult(
                chunk_id=chunk.chunk_id,
                detections=[],
                processing_time_ms=60.0,
                timestamp=time.time()
            )
        
        slow_callback.side_effect = slow_processing
        
        pipeline.register_chunk_callback(slow_callback)
        await pipeline.start()
        
        # Process chunk (should trigger performance warning)
        audio_data = np.random.random((512, 2)).astype(np.float32)
        result = await pipeline.process_audio_chunk(audio_data, 44100, 2)
        
        # Check stats for performance warning
        stats = pipeline.get_stats()
        assert stats['performance_warnings'] > 0
        assert stats['max_processing_time_ms'] >= 50.0
    
    @pytest.mark.asyncio
    async def test_error_handling(self, pipeline_setup):
        """Test error handling in processing callbacks."""
        thread_manager, pipeline = pipeline_setup
        
        # Mock failing callback
        failing_callback = AsyncMock()
        failing_callback.side_effect = ValueError("Processing error")
        
        # Mock successful callback
        success_callback = AsyncMock()
        success_callback.return_value = ProcessingResult(
            chunk_id=1,
            detections=[],
            processing_time_ms=10.0,
            timestamp=time.time()
        )
        
        # Register both callbacks
        pipeline.register_chunk_callback(failing_callback)
        pipeline.register_chunk_callback(success_callback)
        
        await pipeline.start()
        
        # Process chunk
        audio_data = np.random.random((512, 2)).astype(np.float32)
        result = await pipeline.process_audio_chunk(audio_data, 44100, 2)
        
        # Should still get result from successful callback
        assert result is not None
        
        # Check error stats
        stats = pipeline.get_stats()
        assert stats['error_count'] > 0
        assert "Processing error" in stats['last_error']
    
    @pytest.mark.asyncio
    async def test_processing_loop_integration(self, pipeline_setup):
        """Test integration with thread manager through processing loop."""
        thread_manager, pipeline = pipeline_setup
        
        # Mock processing callback
        processed_chunks = []
        
        async def tracking_callback(chunk):
            processed_chunks.append(chunk.chunk_id)
            return ProcessingResult(
                chunk_id=chunk.chunk_id,
                detections=[],
                processing_time_ms=5.0,
                timestamp=time.time()
            )
        
        pipeline.register_chunk_callback(tracking_callback)
        await pipeline.start()
        
        # Add audio data to thread manager queue
        for i in range(5):
            audio_data = np.random.random((512, 2)).astype(np.float32)
            thread_manager.put_audio_data(audio_data)
        
        # Wait for processing
        await asyncio.sleep(0.2)
        
        # Verify chunks were processed
        assert len(processed_chunks) == 5
    
    @pytest.mark.asyncio
    async def test_callback_registration(self, pipeline_setup):
        """Test callback registration and unregistration."""
        thread_manager, pipeline = pipeline_setup
        
        callback1 = AsyncMock()
        callback2 = AsyncMock()
        
        # Register callbacks
        pipeline.register_chunk_callback(callback1)
        pipeline.register_chunk_callback(callback2)
        
        stats = pipeline.get_stats()
        assert stats['registered_chunk_callbacks'] == 2
        
        # Unregister one callback
        pipeline.unregister_chunk_callback(callback1)
        
        stats = pipeline.get_stats()
        assert stats['registered_chunk_callbacks'] == 1
        
        # Test detection callbacks too
        detection_callback = AsyncMock()
        pipeline.register_detection_callback(detection_callback)
        
        stats = pipeline.get_stats()
        assert stats['registered_detection_callbacks'] == 1
        
        pipeline.unregister_detection_callback(detection_callback)
        
        stats = pipeline.get_stats()
        assert stats['registered_detection_callbacks'] == 0
    
    @pytest.mark.asyncio
    async def test_stats_and_reset(self, pipeline_setup):
        """Test statistics collection and reset."""
        thread_manager, pipeline = pipeline_setup
        
        # Mock callback
        mock_callback = AsyncMock()
        mock_callback.return_value = ProcessingResult(
            chunk_id=1,
            detections=[],
            processing_time_ms=25.0,
            timestamp=time.time()
        )
        
        pipeline.register_chunk_callback(mock_callback)
        await pipeline.start()
        
        # Process some chunks
        for i in range(3):
            audio_data = np.random.random((512, 2)).astype(np.float32)
            await pipeline.process_audio_chunk(audio_data, 44100, 2)
        
        # Check stats
        stats = pipeline.get_stats()
        assert stats['chunks_received'] == 3
        assert stats['chunks_processed'] == 3
        assert stats['avg_processing_time_ms'] > 0
        
        # Reset stats
        pipeline.reset_stats()
        
        stats = pipeline.get_stats()
        assert stats['chunks_received'] == 0
        assert stats['chunks_processed'] == 0
        assert stats['error_count'] == 0
        assert stats['last_error'] is None


class TestBatchProcessor:
    """Test batch processor functionality."""
    
    def test_batch_initialization(self):
        """Test batch processor initialization."""
        processor = BatchProcessor(batch_size=5, max_wait_time=0.1)
        
        assert processor.batch_size == 5
        assert processor.max_wait_time == 0.1
        
        stats = processor.get_stats()
        assert stats['current_batch_size'] == 0
        assert stats['batches_processed'] == 0
    
    def test_batch_by_size(self):
        """Test batching by size limit."""
        processor = BatchProcessor(batch_size=3, max_wait_time=1.0)
        
        # Add chunks one by one
        chunks = []
        for i in range(5):
            chunk = ProcessingChunk(
                audio_data=np.random.random((100, 2)).astype(np.float32),
                timestamp=time.time(),
                chunk_id=i,
                sample_rate=44100,
                channels=2
            )
            chunks.append(chunk)
            
            batch = processor.add_chunk(chunk)
            
            if i == 2:  # Third chunk should complete first batch
                assert batch is not None
                assert len(batch) == 3
                assert [c.chunk_id for c in batch] == [0, 1, 2]
            elif i < 2:
                assert batch is None
        
        # Check stats
        stats = processor.get_stats()
        assert stats['batches_processed'] == 1
        assert stats['chunks_batched'] == 3
        assert stats['current_batch_size'] == 2  # Remaining chunks
    
    def test_batch_by_timeout(self):
        """Test batching by timeout."""
        processor = BatchProcessor(batch_size=10, max_wait_time=0.05)
        
        # Add one chunk
        chunk = ProcessingChunk(
            audio_data=np.random.random((100, 2)).astype(np.float32),
            timestamp=time.time(),
            chunk_id=1,
            sample_rate=44100,
            channels=2
        )
        
        batch = processor.add_chunk(chunk)
        assert batch is None  # Should not batch yet
        
        # Wait for timeout
        time.sleep(0.06)
        
        # Add another chunk (should trigger timeout batch)
        chunk2 = ProcessingChunk(
            audio_data=np.random.random((100, 2)).astype(np.float32),
            timestamp=time.time(),
            chunk_id=2,
            sample_rate=44100,
            channels=2
        )
        
        batch = processor.add_chunk(chunk2)
        assert batch is not None
        assert len(batch) == 2  # Both chunks (timeout triggered by second chunk)
        assert batch[0].chunk_id == 1
        assert batch[1].chunk_id == 2
    
    def test_flush_batch(self):
        """Test manual batch flushing."""
        processor = BatchProcessor(batch_size=10, max_wait_time=1.0)
        
        # Add some chunks
        for i in range(3):
            chunk = ProcessingChunk(
                audio_data=np.random.random((100, 2)).astype(np.float32),
                timestamp=time.time(),
                chunk_id=i,
                sample_rate=44100,
                channels=2
            )
            batch = processor.add_chunk(chunk)
            assert batch is None  # Should not auto-batch
        
        # Flush manually
        batch = processor.flush_batch()
        assert batch is not None
        assert len(batch) == 3
        assert [c.chunk_id for c in batch] == [0, 1, 2]
        
        # Flush empty batch
        empty_batch = processor.flush_batch()
        assert empty_batch is None
    
    def test_batch_stats(self):
        """Test batch processor statistics."""
        processor = BatchProcessor(batch_size=2, max_wait_time=0.1)
        
        # Add chunks to create batches
        for i in range(5):
            chunk = ProcessingChunk(
                audio_data=np.random.random((100, 2)).astype(np.float32),
                timestamp=time.time(),
                chunk_id=i,
                sample_rate=44100,
                channels=2
            )
            processor.add_chunk(chunk)
        
        stats = processor.get_stats()
        assert stats['batch_size'] == 2
        assert stats['max_wait_time'] == 0.1
        assert stats['batches_processed'] == 2  # 2 complete batches
        assert stats['chunks_batched'] == 4  # 4 chunks in batches
        assert stats['current_batch_size'] == 1  # 1 remaining chunk
        assert stats['current_batch_age'] >= 0
    
    def test_concurrent_batch_processing(self):
        """Test batch processor thread safety."""
        processor = BatchProcessor(batch_size=5, max_wait_time=0.1)
        
        completed_batches = []
        batch_lock = threading.Lock()
        
        def add_chunks(start_id, count):
            for i in range(count):
                chunk = ProcessingChunk(
                    audio_data=np.random.random((50, 2)).astype(np.float32),
                    timestamp=time.time(),
                    chunk_id=start_id + i,
                    sample_rate=44100,
                    channels=2
                )
                
                batch = processor.add_chunk(chunk)
                if batch:
                    with batch_lock:
                        completed_batches.append(batch)
                
                time.sleep(0.001)  # Small delay
        
        # Start multiple threads adding chunks
        threads = []
        for i in range(3):
            thread = threading.Thread(target=add_chunks, args=(i * 10, 8))
            threads.append(thread)
            thread.start()
        
        # Wait for threads to complete
        for thread in threads:
            thread.join()
        
        # Flush any remaining batch
        final_batch = processor.flush_batch()
        if final_batch:
            completed_batches.append(final_batch)
        
        # Verify results
        total_chunks = sum(len(batch) for batch in completed_batches)
        assert total_chunks == 24  # 3 threads * 8 chunks each
        
        # Verify no chunk IDs are duplicated
        all_chunk_ids = []
        for batch in completed_batches:
            all_chunk_ids.extend(chunk.chunk_id for chunk in batch)
        
        assert len(all_chunk_ids) == len(set(all_chunk_ids))  # No duplicates