"""
Tests for threading management components.

Tests thread coordination, race condition prevention, and audio data flow
with proper synchronization and safety measures.
"""

import pytest
import threading
import time
import queue
import numpy as np
from unittest.mock import Mock, patch
from concurrent.futures import ThreadPoolExecutor

from src.cs2_alttab.threading_manager import (
    ThreadManager, ThreadSafeCounter, ThreadSafeFlag, ThreadState, ThreadInfo
)
from src.cs2_alttab.models import AudioDetection
from datetime import datetime


class TestThreadSafeCounter:
    """Test thread-safe counter implementation."""
    
    def test_initial_value(self):
        """Test counter initialization."""
        counter = ThreadSafeCounter(5)
        assert counter.get() == 5
        
        counter_default = ThreadSafeCounter()
        assert counter_default.get() == 0
    
    def test_increment_decrement(self):
        """Test increment and decrement operations."""
        counter = ThreadSafeCounter(10)
        
        assert counter.increment() == 11
        assert counter.get() == 11
        
        assert counter.decrement() == 10
        assert counter.get() == 10
    
    def test_set_reset(self):
        """Test set and reset operations."""
        counter = ThreadSafeCounter(5)
        
        counter.set(20)
        assert counter.get() == 20
        
        old_value = counter.reset()
        assert old_value == 20
        assert counter.get() == 0
    
    def test_thread_safety(self):
        """Test counter thread safety with concurrent access."""
        counter = ThreadSafeCounter(0)
        num_threads = 10
        increments_per_thread = 100
        
        def increment_worker():
            for _ in range(increments_per_thread):
                counter.increment()
        
        # Start multiple threads
        threads = []
        for _ in range(num_threads):
            thread = threading.Thread(target=increment_worker)
            threads.append(thread)
            thread.start()
        
        # Wait for all threads to complete
        for thread in threads:
            thread.join()
        
        # Verify final count
        expected_count = num_threads * increments_per_thread
        assert counter.get() == expected_count


class TestThreadSafeFlag:
    """Test thread-safe flag implementation."""
    
    def test_initial_state(self):
        """Test flag initialization."""
        flag_false = ThreadSafeFlag(False)
        assert not flag_false.is_set()
        
        flag_true = ThreadSafeFlag(True)
        assert flag_true.is_set()
    
    def test_set_clear(self):
        """Test set and clear operations."""
        flag = ThreadSafeFlag(False)
        
        flag.set()
        assert flag.is_set()
        
        flag.clear()
        assert not flag.is_set()
    
    def test_wait_functionality(self):
        """Test wait and wait_clear functionality."""
        flag = ThreadSafeFlag(False)
        
        # Test wait with timeout
        start_time = time.time()
        result = flag.wait(timeout=0.1)
        elapsed = time.time() - start_time
        
        assert not result  # Should timeout
        assert 0.09 <= elapsed <= 0.15  # Allow some timing variance
        
        # Test successful wait
        def set_flag_delayed():
            time.sleep(0.05)
            flag.set()
        
        thread = threading.Thread(target=set_flag_delayed)
        thread.start()
        
        start_time = time.time()
        result = flag.wait(timeout=0.2)
        elapsed = time.time() - start_time
        
        thread.join()
        
        assert result  # Should succeed
        assert 0.04 <= elapsed <= 0.1
    
    def test_wait_clear_functionality(self):
        """Test wait_clear functionality."""
        flag = ThreadSafeFlag(True)
        
        def clear_flag_delayed():
            time.sleep(0.05)
            flag.clear()
        
        thread = threading.Thread(target=clear_flag_delayed)
        thread.start()
        
        start_time = time.time()
        result = flag.wait_clear(timeout=0.2)
        elapsed = time.time() - start_time
        
        thread.join()
        
        assert result  # Should succeed
        assert 0.04 <= elapsed <= 0.1


class TestThreadManager:
    """Test thread manager functionality."""
    
    @pytest.fixture
    def thread_manager(self):
        """Create thread manager for testing."""
        manager = ThreadManager()
        yield manager
        # Cleanup
        manager.stop_all_threads(timeout=2.0)
    
    def test_initialization(self, thread_manager):
        """Test thread manager initialization."""
        assert not thread_manager.is_shutdown_requested()
        assert len(thread_manager.get_all_thread_info()) == 0
        
        stats = thread_manager.get_queue_stats()
        assert stats['audio_queue_size'] == 0
        assert stats['processing_queue_size'] == 0
        assert stats['ui_queue_size'] == 0
    
    def test_start_stop_thread(self, thread_manager):
        """Test starting and stopping threads."""
        test_flag = threading.Event()
        
        def test_worker():
            test_flag.set()
            # Keep running until shutdown
            while not thread_manager.is_shutdown_requested():
                time.sleep(0.01)
        
        # Start thread
        assert thread_manager.start_thread("test_worker", test_worker)
        
        # Wait for thread to start
        assert test_flag.wait(timeout=1.0)
        
        # Check thread info
        thread_info = thread_manager.get_thread_info("test_worker")
        assert thread_info is not None
        assert thread_info.name == "test_worker"
        assert thread_info.state == ThreadState.RUNNING
        assert thread_info.start_time is not None
        
        # Stop thread
        assert thread_manager.stop_thread("test_worker", timeout=2.0)
        
        # Verify thread stopped
        thread_info = thread_manager.get_thread_info("test_worker")
        assert thread_info.state == ThreadState.STOPPED
    
    def test_thread_error_handling(self, thread_manager):
        """Test thread error handling and callbacks."""
        error_callback_called = threading.Event()
        error_info = {}
        
        def error_callback(thread_name, exception):
            error_info['thread_name'] = thread_name
            error_info['exception'] = exception
            error_callback_called.set()
        
        def failing_worker():
            time.sleep(0.05)  # Brief delay
            raise ValueError("Test error")
        
        # Register error callback
        thread_manager.register_error_callback(error_callback)
        
        # Start failing thread
        assert thread_manager.start_thread("failing_worker", failing_worker)
        
        # Wait for error callback
        assert error_callback_called.wait(timeout=2.0)
        
        # Check error info
        assert error_info['thread_name'] == "failing_worker"
        assert isinstance(error_info['exception'], ValueError)
        assert str(error_info['exception']) == "Test error"
        
        # Check thread state
        thread_info = thread_manager.get_thread_info("failing_worker")
        assert thread_info.state == ThreadState.ERROR
        assert thread_info.error_count == 1
        assert "Test error" in thread_info.last_error
    
    def test_stop_all_threads(self, thread_manager):
        """Test stopping all threads."""
        num_threads = 3
        start_events = []
        
        def worker(worker_id):
            start_events[worker_id].set()
            while not thread_manager.is_shutdown_requested():
                time.sleep(0.01)
        
        # Start multiple threads
        for i in range(num_threads):
            start_events.append(threading.Event())
            thread_manager.start_thread(f"worker_{i}", worker, i)
        
        # Wait for all threads to start
        for event in start_events:
            assert event.wait(timeout=1.0)
        
        # Verify all threads are running
        all_info = thread_manager.get_all_thread_info()
        assert len(all_info) == num_threads
        for info in all_info.values():
            assert info.state == ThreadState.RUNNING
        
        # Stop all threads
        assert thread_manager.stop_all_threads(timeout=3.0)
        
        # Verify all threads stopped
        all_info = thread_manager.get_all_thread_info()
        for info in all_info.values():
            assert info.state == ThreadState.STOPPED
    
    def test_audio_queue_operations(self, thread_manager):
        """Test audio queue operations."""
        # Test putting and getting audio data
        audio_data = np.random.random((1024, 2)).astype(np.float32)
        
        assert thread_manager.put_audio_data(audio_data)
        
        retrieved_data = thread_manager.get_audio_data()
        assert retrieved_data is not None
        np.testing.assert_array_equal(retrieved_data, audio_data)
        
        # Test timeout on empty queue
        empty_data = thread_manager.get_audio_data(timeout=0.01)
        assert empty_data is None
    
    def test_detection_queue_operations(self, thread_manager):
        """Test detection result queue operations."""
        # Create test detection
        detection = AudioDetection(
            sound_name="test_sound",
            confidence=0.9,
            timestamp=datetime.now(),
            audio_chunk=np.random.random((512, 2)).astype(np.float32),
            triggered_action=True
        )
        
        assert thread_manager.put_detection_result(detection)
        
        retrieved_detection = thread_manager.get_detection_result()
        assert retrieved_detection is not None
        assert retrieved_detection.sound_name == "test_sound"
        assert retrieved_detection.confidence == 0.9
        assert retrieved_detection.triggered_action is True
        
        # Test timeout on empty queue
        empty_detection = thread_manager.get_detection_result(timeout=0.01)
        assert empty_detection is None
    
    def test_ui_queue_operations(self, thread_manager):
        """Test UI update queue operations."""
        update_data = {
            'type': 'audio_level',
            'value': 0.75,
            'timestamp': time.time()
        }
        
        assert thread_manager.put_ui_update(update_data)
        
        retrieved_update = thread_manager.get_ui_update()
        assert retrieved_update is not None
        assert retrieved_update['type'] == 'audio_level'
        assert retrieved_update['value'] == 0.75
        
        # Test timeout on empty queue
        empty_update = thread_manager.get_ui_update(timeout=0.01)
        assert empty_update is None
    
    def test_queue_full_handling(self, thread_manager):
        """Test queue full handling."""
        # Fill audio queue to capacity
        audio_data = np.random.random((100, 2)).astype(np.float32)
        
        # Fill queue beyond capacity
        success_count = 0
        for i in range(150):  # More than queue capacity
            if thread_manager.put_audio_data(audio_data, timeout=0.001):
                success_count += 1
            else:
                break
        
        # Should have filled queue and then started failing
        assert success_count == 100  # Queue maxsize
        
        # Verify queue is full
        stats = thread_manager.get_queue_stats()
        assert stats['audio_queue_size'] == 100
    
    def test_clear_queues(self, thread_manager):
        """Test clearing all queues."""
        # Add data to all queues
        audio_data = np.random.random((512, 2)).astype(np.float32)
        detection = AudioDetection(
            sound_name="test",
            confidence=0.8,
            timestamp=datetime.now(),
            audio_chunk=audio_data,
            triggered_action=False
        )
        ui_update = {'type': 'test', 'value': 123}
        
        thread_manager.put_audio_data(audio_data)
        thread_manager.put_detection_result(detection)
        thread_manager.put_ui_update(ui_update)
        
        # Verify queues have data
        stats = thread_manager.get_queue_stats()
        assert stats['audio_queue_size'] > 0
        assert stats['processing_queue_size'] > 0
        assert stats['ui_queue_size'] > 0
        
        # Clear queues
        thread_manager.clear_queues()
        
        # Verify queues are empty
        stats = thread_manager.get_queue_stats()
        assert stats['audio_queue_size'] == 0
        assert stats['processing_queue_size'] == 0
        assert stats['ui_queue_size'] == 0
    
    def test_race_condition_prevention(self, thread_manager):
        """Test race condition prevention in concurrent scenarios."""
        num_producers = 5
        num_consumers = 3
        items_per_producer = 20
        
        produced_items = []
        consumed_items = []
        producer_lock = threading.Lock()
        consumer_lock = threading.Lock()
        
        def producer(producer_id):
            for i in range(items_per_producer):
                audio_data = np.full((100, 2), producer_id * 100 + i, dtype=np.float32)
                if thread_manager.put_audio_data(audio_data, timeout=1.0):
                    with producer_lock:
                        produced_items.append(producer_id * 100 + i)
                time.sleep(0.001)  # Small delay
        
        def consumer(consumer_id):
            while len(consumed_items) < num_producers * items_per_producer:
                audio_data = thread_manager.get_audio_data(timeout=0.1)
                if audio_data is not None:
                    # Extract the identifier from the audio data
                    identifier = int(audio_data[0, 0])
                    with consumer_lock:
                        consumed_items.append(identifier)
                else:
                    # Check if we should stop (all producers done)
                    if len(produced_items) == num_producers * items_per_producer:
                        break
        
        # Start producers and consumers
        threads = []
        
        for i in range(num_producers):
            thread = threading.Thread(target=producer, args=(i,))
            threads.append(thread)
            thread.start()
        
        for i in range(num_consumers):
            thread = threading.Thread(target=consumer, args=(i,))
            threads.append(thread)
            thread.start()
        
        # Wait for all threads
        for thread in threads:
            thread.join(timeout=5.0)
        
        # Verify no data loss and no corruption
        assert len(produced_items) == num_producers * items_per_producer
        assert len(consumed_items) == len(produced_items)
        assert set(produced_items) == set(consumed_items)
    
    def test_shutdown_coordination(self, thread_manager):
        """Test shutdown coordination between threads."""
        shutdown_order = []
        shutdown_lock = threading.Lock()
        
        def coordinated_worker(worker_id):
            # Wait for shutdown signal
            thread_manager.wait_for_shutdown(timeout=2.0)
            
            # Record shutdown order
            with shutdown_lock:
                shutdown_order.append(worker_id)
        
        # Start multiple workers
        num_workers = 5
        for i in range(num_workers):
            thread_manager.start_thread(f"worker_{i}", coordinated_worker, i)
        
        # Brief delay to ensure all threads are waiting
        time.sleep(0.1)
        
        # Trigger shutdown
        start_time = time.time()
        assert thread_manager.stop_all_threads(timeout=3.0)
        shutdown_time = time.time() - start_time
        
        # Verify coordinated shutdown
        assert len(shutdown_order) == num_workers
        assert shutdown_time < 1.0  # Should be fast with coordination
        
        # Verify all workers received shutdown signal
        assert set(shutdown_order) == set(range(num_workers))