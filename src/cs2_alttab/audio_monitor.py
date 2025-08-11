
"""
Main audio monitoring service for the CS2 Audio Alt-Tab system.

This module provides the AudioMonitor class, which coordinates all the
subsystems, including audio capture, sound recognition, and action triggering.
"""

import asyncio
import logging
import threading
import time
import queue
from typing import Optional, Callable, Dict, Any
from datetime import datetime
import psutil
import os

from .audio_capture import WASAPICapture, AudioDevice
from .sound_recognition import SoundRecognitionEngine, RecognitionConfig
from .alttab_controller import AltTabController, TriggerResult
from .fallback_controller import FallbackController, FallbackMethod
from .settings_manager import SettingsManager
from .hotkey_manager import HotkeyManager
from .window_manager import WindowManager
from .template_database import TemplateDatabase
from .processing_pipeline import ProcessingPipeline
from .threading_manager import ThreadManager
from .models import AudioDetection, AppConfig
from .logging_config import get_logger

logger = get_logger(__name__)


class AudioMonitor:
    """
    The main audio monitoring service that coordinates all subsystems.
    
    This class integrates audio capture, sound recognition, window management,
    and action triggering into a cohesive monitoring system.
    """

    def __init__(self, settings_manager: SettingsManager, ui_queue: Optional[queue.Queue] = None):
        """
        Initialize the AudioMonitor.

        Args:
            settings_manager: The settings manager instance
            ui_queue: Optional queue for sending UI updates
        """
        self.settings_manager = settings_manager
        self.ui_queue = ui_queue
        self.config = settings_manager.get_current_config()
        
        # Core components
        self.thread_manager = ThreadManager()
        self.audio_capture: Optional[WASAPICapture] = None
        self.sound_recognition: Optional[SoundRecognitionEngine] = None
        self.alttab_controller = AltTabController()
        self.fallback_controller = FallbackController()
        self.hotkey_manager = HotkeyManager()
        self.window_manager = WindowManager()
        self.template_database = TemplateDatabase()
        self.processing_pipeline: Optional[ProcessingPipeline] = None
        
        # State management
        self._is_running = False
        self._is_suspended = False
        self._stop_event = threading.Event()
        self._monitor_thread: Optional[threading.Thread] = None
        
        # Performance monitoring
        self._performance_stats = {
            'detections_count': 0,
            'false_positives': 0,
            'processing_times': [],
            'memory_usage_mb': 0,
            'cpu_usage_percent': 0.0
        }
        
        # Error handling
        self._error_count = 0
        self._last_error_time = None
        self._max_errors_per_minute = 10
        
        # Initialize components
        self._initialize_components()

    def _initialize_components(self):
        """Initialize all monitoring components."""
        try:
            # Load templates
            self.template_database.load_default_templates()
            
            # Initialize audio capture
            self.audio_capture = WASAPICapture(self.config)
            
            # Initialize sound recognition
            recognition_config = RecognitionConfig(
                chunk_size_ms=100,
                overlap_ms=50,
                max_processing_time_ms=50
            )
            self.sound_recognition = SoundRecognitionEngine(
                config=recognition_config
            )
            # Load default templates so matching works out of the box
            try:
                self.sound_recognition.initialize_templates()
            except Exception as e:
                logger.warning(f"Template initialization failed: {e}")
            
            # Initialize processing pipeline
            self.processing_pipeline = ProcessingPipeline(
                thread_manager=self.thread_manager,
                max_workers=2
            )
            
            # Register hotkeys
            self._register_hotkeys()
            
            logger.info("AudioMonitor components initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize AudioMonitor components: {e}")
            raise

    def _register_hotkeys(self):
        """Register global hotkeys for suspend/resume and emergency stop."""
        try:
            # Suspend/resume hotkey
            if self.config.suspend_resume_hotkey:
                self.hotkey_manager.register_hotkey(
                    self.config.suspend_resume_hotkey,
                    self.toggle_monitoring
                )
            
            # Emergency stop hotkey
            if self.config.emergency_stop_hotkey:
                self.hotkey_manager.register_hotkey(
                    self.config.emergency_stop_hotkey,
                    self.emergency_stop
                )
                
        except Exception as e:
            logger.warning(f"Failed to register hotkeys: {e}")

    def start(self) -> bool:
        """
        Start the audio monitoring service.
        
        Returns:
            True if started successfully, False otherwise
        """
        if self._is_running:
            logger.warning("Audio monitor is already running")
            return False

        try:
            # Validate configuration
            config_errors = self.config.validate()
            if config_errors:
                logger.error(f"Invalid configuration: {config_errors}")
                return False
            
            # Check if CS2 is running (optional warning)
            if not self.window_manager.is_cs2_active():
                logger.warning("CS2 is not currently running")
                if self.ui_queue:
                    self.ui_queue.put(("warning", "CS2 not detected", "CS2 is not currently running"))
            
            # Start audio capture
            if not self.audio_capture.start_capture():
                logger.error("Failed to start audio capture")
                return False
            
            # Start processing pipeline (async)
            asyncio.run(self.processing_pipeline.start())
            
            # Start monitoring thread
            self._stop_event.clear()
            self._is_running = True
            self._monitor_thread = threading.Thread(target=self._monitoring_loop, daemon=True)
            self._monitor_thread.start()
            
            logger.info("Audio monitor started successfully")
            if self.ui_queue:
                self.ui_queue.put(("status", "started", "Audio monitoring started"))
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to start audio monitor: {e}")
            self._cleanup()
            return False

    def stop(self) -> bool:
        """
        Stop the audio monitoring service.
        
        Returns:
            True if stopped successfully, False otherwise
        """
        if not self._is_running:
            logger.warning("Audio monitor is not running")
            return False

        try:
            logger.info("Stopping audio monitor...")
            
            # Signal stop
            self._stop_event.set()
            self._is_running = False
            
            # Wait for monitoring thread
            if self._monitor_thread and self._monitor_thread.is_alive():
                self._monitor_thread.join(timeout=5.0)
                if self._monitor_thread.is_alive():
                    logger.warning("Monitoring thread did not stop gracefully")
            
            # Cleanup components
            self._cleanup()
            
            logger.info("Audio monitor stopped successfully")
            if self.ui_queue:
                self.ui_queue.put(("status", "stopped", "Audio monitoring stopped"))
            
            return True
            
        except Exception as e:
            logger.error(f"Error stopping audio monitor: {e}")
            return False

    def _cleanup(self):
        """Clean up resources."""
        try:
            if self.processing_pipeline:
                asyncio.run(self.processing_pipeline.stop())
            
            if self.audio_capture:
                self.audio_capture.stop_capture()
            
            self.hotkey_manager.unregister_all_hotkeys()
            
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")

    def toggle_monitoring(self):
        """Toggle monitoring suspension (hotkey callback)."""
        if self._is_suspended:
            self.resume_monitoring()
        else:
            self.suspend_monitoring()

    def suspend_monitoring(self):
        """Suspend monitoring without stopping audio capture."""
        self._is_suspended = True
        logger.info("Audio monitoring suspended")
        if self.ui_queue:
            self.ui_queue.put(("status", "suspended", "Monitoring suspended"))

    def resume_monitoring(self):
        """Resume monitoring."""
        self._is_suspended = False
        logger.info("Audio monitoring resumed")
        if self.ui_queue:
            self.ui_queue.put(("status", "resumed", "Monitoring resumed"))

    def emergency_stop(self):
        """Emergency stop (hotkey callback)."""
        logger.info("Emergency stop triggered")
        self.stop()

    def _monitoring_loop(self):
        """Main monitoring loop."""
        logger.info("Starting monitoring loop")
        
        while not self._stop_event.is_set() and self._is_running:
            try:
                # Update performance stats
                self._update_performance_stats()
                
                # Skip processing if suspended
                if self._is_suspended:
                    time.sleep(0.1)
                    continue
                
                # Check if CS2 is active (if configured)
                if not self.window_manager.is_cs2_active():
                    time.sleep(0.1)
                    continue
                
                # Read audio chunk
                audio_chunk = self.audio_capture.read_chunk()
                if audio_chunk is None:
                    time.sleep(0.01)
                    continue
                
                # Process audio for sound recognition
                start_time = time.time()
                detection_result = self.sound_recognition.process_audio_chunk(audio_chunk)
                processing_time = (time.time() - start_time) * 1000
                
                # Record processing time
                self._performance_stats['processing_times'].append(processing_time)
                if len(self._performance_stats['processing_times']) > 100:
                    self._performance_stats['processing_times'].pop(0)
                
                # Handle detection
                # process_audio_chunk may return list; normalize
                if detection_result:
                    if isinstance(detection_result, list):
                        for det in detection_result:
                            if det:
                                self._handle_detection(det)
                    else:
                        self._handle_detection(detection_result)
                
                # Enforce performance limits
                if processing_time > 50:  # 50ms limit
                    logger.warning(f"Processing time exceeded limit: {processing_time:.1f}ms")
                
                # Small sleep to prevent excessive CPU usage
                time.sleep(0.001)
                
            except Exception as e:
                self._handle_error(e)
        
        logger.info("Monitoring loop ended")

    def _handle_detection(self, detection: AudioDetection):
        """Handle a sound detection."""
        try:
            self._performance_stats['detections_count'] += 1
            
            logger.info(f"Detected: {detection.sound_name} (confidence: {detection.confidence:.2f})")
            
            # Send to UI
            if self.ui_queue:
                self.ui_queue.put(("detection", detection.sound_name, detection.confidence))
            
            # Trigger alt-tab if confidence is high enough
            if detection.confidence >= self.config.confidence_threshold:
                success = self._trigger_alt_tab()
                detection.triggered_action = success
                
                if success:
                    logger.info(f"Alt-tab triggered for: {detection.sound_name}")
                else:
                    logger.warning(f"Alt-tab failed for: {detection.sound_name}")
                    self._performance_stats['false_positives'] += 1
            
        except Exception as e:
            logger.error(f"Error handling detection: {e}")

    def _trigger_alt_tab(self) -> bool:
        """Trigger alt-tab using configured method with fallbacks."""
        try:
            # Try primary method
            if self.config.preferred_trigger_method == "sendinput":
                attempt = self.alttab_controller.trigger_alt_tab()
                return (
                    attempt is not None and 
                    attempt.result in (TriggerResult.SUCCESS, TriggerResult.FALLBACK_SUCCESS)
                )

            # Try fallback methods if enabled or when a specific fallback is preferred
            if self.config.enable_fallback_methods:
                preferred = None
                if self.config.preferred_trigger_method == "setforeground":
                    preferred = FallbackMethod.SET_FOREGROUND_WINDOW
                elif self.config.preferred_trigger_method == "showwindow":
                    preferred = FallbackMethod.SHOW_WINDOW_SET_ACTIVE
                elif self.config.preferred_trigger_method == "postmessage":
                    preferred = FallbackMethod.POST_MESSAGE_KEYDOWN
                result = self.fallback_controller.trigger_fallback(preferred)
                return bool(result and result.success)

            return False
            
        except Exception as e:
            logger.error(f"Error triggering alt-tab: {e}")
            return False

    def _update_performance_stats(self):
        """Update performance monitoring statistics."""
        try:
            # Update memory usage
            process = psutil.Process(os.getpid())
            self._performance_stats['memory_usage_mb'] = process.memory_info().rss / 1024 / 1024
            
            # Update CPU usage
            self._performance_stats['cpu_usage_percent'] = process.cpu_percent()
            
            # Check performance limits
            if self._performance_stats['memory_usage_mb'] > 100:  # 100MB limit
                logger.warning(f"Memory usage high: {self._performance_stats['memory_usage_mb']:.1f}MB")
            
            if self._performance_stats['cpu_usage_percent'] > 5:  # 5% CPU limit
                logger.warning(f"CPU usage high: {self._performance_stats['cpu_usage_percent']:.1f}%")
                
        except Exception as e:
            logger.error(f"Error updating performance stats: {e}")

    def _handle_error(self, error: Exception):
        """Handle errors with rate limiting."""
        current_time = time.time()
        
        # Rate limit errors
        if self._last_error_time and (current_time - self._last_error_time) < 60:
            self._error_count += 1
            if self._error_count > self._max_errors_per_minute:
                logger.critical("Too many errors, stopping monitoring")
                self.stop()
                return
        else:
            self._error_count = 1
        
        self._last_error_time = current_time
        
        logger.error(f"Error in monitoring loop: {error}")
        
        if self.ui_queue:
            self.ui_queue.put(("error", "Monitoring Error", str(error)))
        
        # Brief pause before continuing
        time.sleep(1)

    def get_performance_stats(self) -> Dict[str, Any]:
        """Get current performance statistics."""
        stats = self._performance_stats.copy()
        
        # Calculate average processing time
        if stats['processing_times']:
            stats['avg_processing_time_ms'] = sum(stats['processing_times']) / len(stats['processing_times'])
            stats['max_processing_time_ms'] = max(stats['processing_times'])
        else:
            stats['avg_processing_time_ms'] = 0
            stats['max_processing_time_ms'] = 0
        
        return stats

    def is_running(self) -> bool:
        """Check if the monitor is running."""
        return self._is_running

    def is_suspended(self) -> bool:
        """Check if the monitor is suspended."""
        return self._is_suspended
