"""
Audio processing pipeline for CS2 Audio Alt-Tab system.

This module provides async audio chunk processing with proper threading
coordination and performance monitoring.
"""

import asyncio
import time
import threading
from typing import Optional, Callable, List, Dict, Any, Awaitable
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from .logging_config import get_logger
from .models import AudioDetection
from .threading_manager import ThreadManager, ThreadSafeCounter, ThreadSafeFlag


@dataclass
class ProcessingChunk:
    """Represents an audio chunk for processing."""
    audio_data: np.ndarray
    timestamp: float
    chunk_id: int
    sample_rate: int
    channels: int


@dataclass
class ProcessingResult:
    """Result of audio chunk processing."""
    chunk_id: int
    detections: List[AudioDetection]
    processing_time_ms: float
    timestamp: float


class ProcessingPipeline:
    """
    Async audio chunk processing pipeline.
    
    Handles audio data processing in separate threads with async coordination,
    proper error handling, and performance monitoring.
    """
    
    def __init__(self, thread_manager: ThreadManager, max_workers: int = 2):
        """
        Initialize processing pipeline.
        
        Args:
            thread_manager: Thread manager instance
            max_workers: Maximum number of processing worker threads
        """
        self.thread_manager = thread_manager
        self.max_workers = max_workers
        self.logger = get_logger(f"{__name__}.ProcessingPipeline")
        
        # Processing state
        self._is_running = ThreadSafeFlag(False)
        self._chunk_counter = ThreadSafeCounter(0)
        self._processed_counter = ThreadSafeCounter(0)
        
        # Async coordination
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._executor: Optional[ThreadPoolExecutor] = None
        self._processing_tasks: List[asyncio.Task] = []
        
        # Processing callbacks
        self._detection_callbacks: List[Callable[[AudioDetection], Awaitable[None]]] = []
        self._chunk_callbacks: List[Callable[[ProcessingChunk], Awaitable[ProcessingResult]]] = []
        
        # Performance monitoring
        self._processing_times: List[float] = []
        self._max_processing_time = 50.0  # 50ms target per chunk
        self._performance_warnings = ThreadSafeCounter(0)
        
        # Error handling
        self._error_count = ThreadSafeCounter(0)
        self._last_error: Optional[str] = None
        self._error_lock = threading.Lock()
        
        self.logger.info(f"ProcessingPipeline initialized with {max_workers} workers")
    
    async def start(self) -> bool:
        """
        Start the processing pipeline.
        
        Returns:
            True if started successfully
        """
        if self._is_running.is_set():
            self.logger.warning("Processing pipeline already running")
            return True
        
        try:
            # Get current event loop
            self._loop = asyncio.get_running_loop()
            
            # Create thread pool executor
            self._executor = ThreadPoolExecutor(
                max_workers=self.max_workers,
                thread_name_prefix="AudioProcessor"
            )
            
            # Start processing task
            processing_task = asyncio.create_task(self._processing_loop())
            self._processing_tasks.append(processing_task)
            
            self._is_running.set()
            self.logger.info("Processing pipeline started")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to start processing pipeline: {e}")
            await self.stop()
            return False
    
    async def stop(self) -> None:
        """Stop the processing pipeline."""
        if not self._is_running.is_set():
            return
        
        self.logger.info("Stopping processing pipeline")
        self._is_running.clear()
        
        # Cancel processing tasks
        for task in self._processing_tasks:
            if not task.done():
                task.cancel()
        
        # Wait for tasks to complete
        if self._processing_tasks:
            await asyncio.gather(*self._processing_tasks, return_exceptions=True)
        
        # Shutdown executor
        if self._executor:
            self._executor.shutdown(wait=True)
            self._executor = None
        
        self._processing_tasks.clear()
        self._loop = None
        
        self.logger.info("Processing pipeline stopped")
    
    async def process_audio_chunk(self, audio_data: np.ndarray, sample_rate: int, channels: int) -> Optional[ProcessingResult]:
        """
        Process a single audio chunk asynchronously.
        
        Args:
            audio_data: Audio data to process
            sample_rate: Sample rate of audio data
            channels: Number of audio channels
            
        Returns:
            Processing result or None if processing failed
        """
        if not self._is_running.is_set():
            return None
        
        chunk_id = self._chunk_counter.increment()
        chunk = ProcessingChunk(
            audio_data=audio_data,
            timestamp=time.time(),
            chunk_id=chunk_id,
            sample_rate=sample_rate,
            channels=channels
        )
        
        try:
            start_time = time.perf_counter()
            
            # Process chunk through registered callbacks
            detections = []
            for callback in self._chunk_callbacks:
                try:
                    result = await callback(chunk)
                    if result and result.detections:
                        detections.extend(result.detections)
                except Exception as e:
                    self.logger.error(f"Chunk processing callback error: {e}")
                    self._increment_error_count(str(e))
            
            processing_time_ms = (time.perf_counter() - start_time) * 1000
            
            # Monitor performance
            self._processing_times.append(processing_time_ms)
            if len(self._processing_times) > 100:
                self._processing_times.pop(0)
            
            if processing_time_ms > self._max_processing_time:
                self._performance_warnings.increment()
                self.logger.warning(f"Slow processing: {processing_time_ms:.1f}ms > {self._max_processing_time}ms")
            
            result = ProcessingResult(
                chunk_id=chunk_id,
                detections=detections,
                processing_time_ms=processing_time_ms,
                timestamp=chunk.timestamp
            )
            
            self._processed_counter.increment()
            
            # Call detection callbacks for each detection
            for detection in detections:
                for callback in self._detection_callbacks:
                    try:
                        await callback(detection)
                    except Exception as e:
                        self.logger.error(f"Detection callback error: {e}")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error processing audio chunk {chunk_id}: {e}")
            self._increment_error_count(str(e))
            return None
    
    async def _processing_loop(self) -> None:
        """Main processing loop running in async task."""
        self.logger.debug("Processing loop started")
        
        try:
            while self._is_running.is_set() and not self.thread_manager.is_shutdown_requested():
                try:
                    # Get audio data from thread manager
                    audio_data = self.thread_manager.get_audio_data(timeout=0.1)
                    
                    if audio_data is not None:
                        # Process the chunk
                        result = await self.process_audio_chunk(
                            audio_data=audio_data,
                            sample_rate=44100,  # Default, should be configurable
                            channels=2  # Default, should be configurable
                        )
                        
                        if result and result.detections:
                            # Put detection results back to thread manager
                            for detection in result.detections:
                                self.thread_manager.put_detection_result(detection)
                    
                    # Small async sleep to prevent busy waiting
                    await asyncio.sleep(0.001)  # 1ms
                    
                except asyncio.CancelledError:
                    break
                except Exception as e:
                    self.logger.error(f"Error in processing loop: {e}")
                    self._increment_error_count(str(e))
                    await asyncio.sleep(0.1)  # Longer sleep on error
        
        except Exception as e:
            self.logger.error(f"Processing loop fatal error: {e}")
        finally:
            self.logger.debug("Processing loop ended")
    
    def register_chunk_callback(self, callback: Callable[[ProcessingChunk], Awaitable[ProcessingResult]]) -> None:
        """
        Register callback for processing audio chunks.
        
        Args:
            callback: Async callback function that processes chunks
        """
        self._chunk_callbacks.append(callback)
        self.logger.debug(f"Registered chunk callback: {len(self._chunk_callbacks)} total")
    
    def unregister_chunk_callback(self, callback: Callable[[ProcessingChunk], Awaitable[ProcessingResult]]) -> None:
        """Unregister chunk processing callback."""
        if callback in self._chunk_callbacks:
            self._chunk_callbacks.remove(callback)
            self.logger.debug(f"Unregistered chunk callback: {len(self._chunk_callbacks)} remaining")
    
    def register_detection_callback(self, callback: Callable[[AudioDetection], Awaitable[None]]) -> None:
        """
        Register callback for detection results.
        
        Args:
            callback: Async callback function for detections
        """
        self._detection_callbacks.append(callback)
        self.logger.debug(f"Registered detection callback: {len(self._detection_callbacks)} total")
    
    def unregister_detection_callback(self, callback: Callable[[AudioDetection], Awaitable[None]]) -> None:
        """Unregister detection callback."""
        if callback in self._detection_callbacks:
            self._detection_callbacks.remove(callback)
            self.logger.debug(f"Unregistered detection callback: {len(self._detection_callbacks)} remaining")
    
    def _increment_error_count(self, error_message: str) -> None:
        """Thread-safe error count increment."""
        with self._error_lock:
            self._error_count.increment()
            self._last_error = error_message
    
    def is_running(self) -> bool:
        """Check if processing pipeline is running."""
        return self._is_running.is_set()
    
    def get_stats(self) -> Dict[str, Any]:
        """Get processing pipeline statistics."""
        avg_processing_time = 0.0
        if self._processing_times:
            avg_processing_time = sum(self._processing_times) / len(self._processing_times)
        
        max_processing_time = max(self._processing_times) if self._processing_times else 0.0
        
        return {
            'is_running': self._is_running.is_set(),
            'chunks_received': self._chunk_counter.get(),
            'chunks_processed': self._processed_counter.get(),
            'error_count': self._error_count.get(),
            'last_error': self._last_error,
            'performance_warnings': self._performance_warnings.get(),
            'avg_processing_time_ms': avg_processing_time,
            'max_processing_time_ms': max_processing_time,
            'target_processing_time_ms': self._max_processing_time,
            'registered_chunk_callbacks': len(self._chunk_callbacks),
            'registered_detection_callbacks': len(self._detection_callbacks)
        }
    
    def reset_stats(self) -> None:
        """Reset processing statistics."""
        self._chunk_counter.reset()
        self._processed_counter.reset()
        self._error_count.reset()
        self._performance_warnings.reset()
        self._processing_times.clear()
        with self._error_lock:
            self._last_error = None
        
        self.logger.debug("Processing statistics reset")


class BatchProcessor:
    """
    Batch processor for handling multiple audio chunks efficiently.
    
    Processes multiple chunks together to improve throughput and reduce
    per-chunk overhead.
    """
    
    def __init__(self, batch_size: int = 4, max_wait_time: float = 0.05):
        """
        Initialize batch processor.
        
        Args:
            batch_size: Maximum number of chunks to batch together
            max_wait_time: Maximum time to wait for batch to fill (seconds)
        """
        self.batch_size = batch_size
        self.max_wait_time = max_wait_time
        self.logger = get_logger(f"{__name__}.BatchProcessor")
        
        # Batch state
        self._current_batch: List[ProcessingChunk] = []
        self._batch_start_time: Optional[float] = None
        self._batch_lock = threading.Lock()
        
        # Statistics
        self._batches_processed = ThreadSafeCounter(0)
        self._chunks_batched = ThreadSafeCounter(0)
    
    def add_chunk(self, chunk: ProcessingChunk) -> Optional[List[ProcessingChunk]]:
        """
        Add chunk to current batch.
        
        Args:
            chunk: Chunk to add to batch
            
        Returns:
            Complete batch if ready for processing, None otherwise
        """
        with self._batch_lock:
            # Start new batch if empty
            if not self._current_batch:
                self._batch_start_time = time.time()
            
            self._current_batch.append(chunk)
            
            # Check if batch is ready
            batch_full = len(self._current_batch) >= self.batch_size
            batch_timeout = (
                self._batch_start_time is not None and
                time.time() - self._batch_start_time >= self.max_wait_time
            )
            
            if batch_full or batch_timeout:
                # Return completed batch
                completed_batch = self._current_batch.copy()
                self._current_batch.clear()
                self._batch_start_time = None
                
                self._batches_processed.increment()
                self._chunks_batched.increment(len(completed_batch))
                
                return completed_batch
            
            return None
    
    def flush_batch(self) -> Optional[List[ProcessingChunk]]:
        """
        Flush current batch regardless of size or time.
        
        Returns:
            Current batch if not empty, None otherwise
        """
        with self._batch_lock:
            if self._current_batch:
                completed_batch = self._current_batch.copy()
                self._current_batch.clear()
                self._batch_start_time = None
                
                self._batches_processed.increment()
                self._chunks_batched.increment(len(completed_batch))
                
                return completed_batch
            
            return None
    
    def get_stats(self) -> Dict[str, Any]:
        """Get batch processor statistics."""
        with self._batch_lock:
            current_batch_size = len(self._current_batch)
            batch_age = (
                time.time() - self._batch_start_time
                if self._batch_start_time is not None
                else 0.0
            )
        
        return {
            'batch_size': self.batch_size,
            'max_wait_time': self.max_wait_time,
            'current_batch_size': current_batch_size,
            'current_batch_age': batch_age,
            'batches_processed': self._batches_processed.get(),
            'chunks_batched': self._chunks_batched.get()
        }