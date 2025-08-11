"""
Threading management for CS2 Audio Alt-Tab system.

This module provides thread coordination and management for separate capture,
processing, and UI threads with proper synchronization and safety measures.
"""

import asyncio
import threading
import queue
import time
from typing import Optional, Callable, Dict, Any, List
from dataclasses import dataclass
from enum import Enum
import concurrent.futures
import numpy as np

from .logging_config import get_logger
from .models import AudioDetection


class ThreadState(Enum):
    """Thread state enumeration."""
    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    ERROR = "error"


@dataclass
class ThreadInfo:
    """Information about a managed thread."""
    name: str
    thread: Optional[threading.Thread]
    state: ThreadState
    start_time: Optional[float]
    error_count: int
    last_error: Optional[str]


class ThreadSafeCounter:
    """Thread-safe counter using atomic operations."""
    
    def __init__(self, initial_value: int = 0):
        self._value = initial_value
        self._lock = threading.Lock()
    
    def increment(self, amount: int = 1) -> int:
        """Increment counter and return new value."""
        with self._lock:
            self._value += amount
            return self._value
    
    def decrement(self) -> int:
        """Decrement counter and return new value."""
        with self._lock:
            self._value -= 1
            return self._value
    
    def get(self) -> int:
        """Get current value."""
        with self._lock:
            return self._value
    
    def set(self, value: int) -> None:
        """Set counter value."""
        with self._lock:
            self._value = value
    
    def reset(self) -> int:
        """Reset counter to zero and return previous value."""
        with self._lock:
            old_value = self._value
            self._value = 0
            return old_value


class ThreadSafeFlag:
    """Thread-safe boolean flag using atomic operations."""
    
    def __init__(self, initial_value: bool = False):
        self._value = initial_value
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
    
    def set(self) -> None:
        """Set flag to True."""
        with self._condition:
            self._value = True
            self._condition.notify_all()
    
    def clear(self) -> None:
        """Set flag to False."""
        with self._condition:
            self._value = False
            self._condition.notify_all()
    
    def is_set(self) -> bool:
        """Check if flag is set."""
        with self._lock:
            return self._value
    
    def wait(self, timeout: Optional[float] = None) -> bool:
        """Wait for flag to be set."""
        with self._condition:
            return self._condition.wait_for(lambda: self._value, timeout=timeout)
    
    def wait_clear(self, timeout: Optional[float] = None) -> bool:
        """Wait for flag to be cleared."""
        with self._condition:
            return self._condition.wait_for(lambda: not self._value, timeout=timeout)


class ThreadManager:
    """
    Manages separate threads for audio capture, processing, and UI updates.
    
    Provides thread coordination, lifecycle management, and safety measures
    to prevent race conditions and ensure proper resource cleanup.
    """
    
    def __init__(self):
        """Initialize thread manager."""
        self.logger = get_logger(f"{__name__}.ThreadManager")
        
        # Thread management
        self._threads: Dict[str, ThreadInfo] = {}
        self._shutdown_flag = ThreadSafeFlag(False)
        self._thread_lock = threading.RLock()
        
        # Thread communication queues
        self._audio_queue: queue.Queue = queue.Queue(maxsize=100)
        self._processing_queue: queue.Queue = queue.Queue(maxsize=50)
        self._ui_queue: queue.Queue = queue.Queue(maxsize=20)
        
        # Performance monitoring
        self._queue_stats = ThreadSafeCounter(0)
        self._processing_stats = ThreadSafeCounter(0)
        
        # Error handling
        self._error_callbacks: List[Callable[[str, Exception], None]] = []
        
        self.logger.info("ThreadManager initialized")
    
    def start_thread(self, name: str, target: Callable, *args, daemon: bool = True, **kwargs) -> bool:
        """
        Start a managed thread with error handling and monitoring.
        
        Args:
            name: Thread name for identification
            target: Thread target function
            daemon: Whether thread should be daemon
            *args, **kwargs: Arguments for target function
            
        Returns:
            True if thread started successfully
        """
        with self._thread_lock:
            if name in self._threads:
                thread_info = self._threads[name]
                if thread_info.state in [ThreadState.RUNNING, ThreadState.STARTING]:
                    self.logger.warning(f"Thread {name} already running")
                    return True
            
            try:
                # Create thread info
                thread_info = ThreadInfo(
                    name=name,
                    thread=None,
                    state=ThreadState.STARTING,
                    start_time=None,
                    error_count=0,
                    last_error=None
                )
                
                # Create wrapper function with error handling
                def thread_wrapper():
                    try:
                        thread_info.start_time = time.time()
                        thread_info.state = ThreadState.RUNNING
                        self.logger.debug(f"Thread {name} started")
                        
                        # Run target function
                        target(*args, **kwargs)
                        
                    except Exception as e:
                        thread_info.error_count += 1
                        thread_info.last_error = str(e)
                        thread_info.state = ThreadState.ERROR
                        self.logger.error(f"Thread {name} error: {e}")
                        
                        # Call error callbacks
                        for callback in self._error_callbacks:
                            try:
                                callback(name, e)
                            except Exception as cb_error:
                                self.logger.error(f"Error callback failed: {cb_error}")
                    
                    finally:
                        if thread_info.state != ThreadState.ERROR:
                            thread_info.state = ThreadState.STOPPED
                        self.logger.debug(f"Thread {name} ended")
                
                # Create and start thread
                thread = threading.Thread(
                    target=thread_wrapper,
                    name=name,
                    daemon=daemon
                )
                
                thread_info.thread = thread
                self._threads[name] = thread_info
                
                thread.start()
                
                self.logger.info(f"Started thread: {name}")
                return True
                
            except Exception as e:
                self.logger.error(f"Failed to start thread {name}: {e}")
                return False
    
    def stop_thread(self, name: str, timeout: float = 5.0) -> bool:
        """
        Stop a managed thread gracefully.
        
        Args:
            name: Thread name to stop
            timeout: Maximum time to wait for thread to stop
            
        Returns:
            True if thread stopped successfully
        """
        with self._thread_lock:
            if name not in self._threads:
                self.logger.warning(f"Thread {name} not found")
                return True
            
            thread_info = self._threads[name]
            if thread_info.state == ThreadState.STOPPED:
                return True
            
            if not thread_info.thread or not thread_info.thread.is_alive():
                thread_info.state = ThreadState.STOPPED
                return True
            
            try:
                thread_info.state = ThreadState.STOPPING
                self.logger.debug(f"Stopping thread: {name}")
                
                # Signal shutdown (threads should check _shutdown_flag)
                self._shutdown_flag.set()
                
                # Wait for thread to finish
                thread_info.thread.join(timeout=timeout)
                
                if thread_info.thread.is_alive():
                    self.logger.warning(f"Thread {name} did not stop within {timeout}s")
                    return False
                
                thread_info.state = ThreadState.STOPPED
                self.logger.info(f"Stopped thread: {name}")
                return True
                
            except Exception as e:
                self.logger.error(f"Error stopping thread {name}: {e}")
                return False
    
    def stop_all_threads(self, timeout: float = 10.0) -> bool:
        """
        Stop all managed threads.
        
        Args:
            timeout: Maximum time to wait for all threads to stop
            
        Returns:
            True if all threads stopped successfully
        """
        self.logger.info("Stopping all threads")
        
        # Signal global shutdown
        self._shutdown_flag.set()
        
        success = True
        start_time = time.time()
        
        with self._thread_lock:
            thread_names = list(self._threads.keys())
        
        for name in thread_names:
            remaining_time = max(0, timeout - (time.time() - start_time))
            if not self.stop_thread(name, timeout=remaining_time):
                success = False
        
        # Clear shutdown flag for potential restart
        self._shutdown_flag.clear()
        
        if success:
            self.logger.info("All threads stopped successfully")
        else:
            self.logger.warning("Some threads did not stop cleanly")
        
        return success
    
    def is_shutdown_requested(self) -> bool:
        """Check if shutdown has been requested."""
        return self._shutdown_flag.is_set()
    
    def wait_for_shutdown(self, timeout: Optional[float] = None) -> bool:
        """Wait for shutdown signal."""
        return self._shutdown_flag.wait(timeout=timeout)
    
    def get_thread_info(self, name: str) -> Optional[ThreadInfo]:
        """Get information about a managed thread."""
        with self._thread_lock:
            return self._threads.get(name)
    
    def get_all_thread_info(self) -> Dict[str, ThreadInfo]:
        """Get information about all managed threads."""
        with self._thread_lock:
            return self._threads.copy()
    
    def is_thread_running(self, name: str) -> bool:
        """Check if a thread is currently running."""
        thread_info = self.get_thread_info(name)
        return thread_info is not None and thread_info.state == ThreadState.RUNNING
    
    def register_error_callback(self, callback: Callable[[str, Exception], None]) -> None:
        """Register callback for thread errors."""
        self._error_callbacks.append(callback)
    
    def unregister_error_callback(self, callback: Callable[[str, Exception], None]) -> None:
        """Unregister error callback."""
        if callback in self._error_callbacks:
            self._error_callbacks.remove(callback)
    
    # Queue management methods
    
    def put_audio_data(self, audio_data: np.ndarray, timeout: float = 0.1) -> bool:
        """
        Put audio data into processing queue.
        
        Args:
            audio_data: Audio data to queue
            timeout: Maximum time to wait if queue is full
            
        Returns:
            True if data was queued successfully
        """
        try:
            self._audio_queue.put(audio_data, timeout=timeout)
            self._queue_stats.increment()
            return True
        except queue.Full:
            self.logger.warning("Audio queue full, dropping data")
            return False
    
    def get_audio_data(self, timeout: float = 0.1) -> Optional[np.ndarray]:
        """
        Get audio data from queue.
        
        Args:
            timeout: Maximum time to wait for data
            
        Returns:
            Audio data or None if timeout
        """
        try:
            return self._audio_queue.get(timeout=timeout)
        except queue.Empty:
            return None
    
    def put_detection_result(self, detection: AudioDetection, timeout: float = 0.1) -> bool:
        """
        Put detection result into UI queue.
        
        Args:
            detection: Detection result to queue
            timeout: Maximum time to wait if queue is full
            
        Returns:
            True if result was queued successfully
        """
        try:
            self._processing_queue.put(detection, timeout=timeout)
            return True
        except queue.Full:
            self.logger.warning("Processing queue full, dropping detection")
            return False
    
    def get_detection_result(self, timeout: float = 0.1) -> Optional[AudioDetection]:
        """
        Get detection result from queue.
        
        Args:
            timeout: Maximum time to wait for result
            
        Returns:
            Detection result or None if timeout
        """
        try:
            return self._processing_queue.get(timeout=timeout)
        except queue.Empty:
            return None
    
    def put_ui_update(self, update_data: Dict[str, Any], timeout: float = 0.1) -> bool:
        """
        Put UI update data into queue.
        
        Args:
            update_data: UI update data to queue
            timeout: Maximum time to wait if queue is full
            
        Returns:
            True if update was queued successfully
        """
        try:
            self._ui_queue.put(update_data, timeout=timeout)
            return True
        except queue.Full:
            self.logger.warning("UI queue full, dropping update")
            return False
    
    def get_ui_update(self, timeout: float = 0.1) -> Optional[Dict[str, Any]]:
        """
        Get UI update from queue.
        
        Args:
            timeout: Maximum time to wait for update
            
        Returns:
            UI update data or None if timeout
        """
        try:
            return self._ui_queue.get(timeout=timeout)
        except queue.Empty:
            return None
    
    def get_queue_stats(self) -> Dict[str, Any]:
        """Get queue statistics."""
        return {
            'audio_queue_size': self._audio_queue.qsize(),
            'processing_queue_size': self._processing_queue.qsize(),
            'ui_queue_size': self._ui_queue.qsize(),
            'total_queued_items': self._queue_stats.get(),
            'total_processed_items': self._processing_stats.get()
        }
    
    def clear_queues(self) -> None:
        """Clear all queues."""
        # Clear queues by consuming all items
        while not self._audio_queue.empty():
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                break
        
        while not self._processing_queue.empty():
            try:
                self._processing_queue.get_nowait()
            except queue.Empty:
                break
        
        while not self._ui_queue.empty():
            try:
                self._ui_queue.get_nowait()
            except queue.Empty:
                break
        
        self.logger.debug("All queues cleared")