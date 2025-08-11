"""
CS2 Audio Alt-Tab System

A Windows desktop application that monitors system audio output in real-time,
detects specific Counter-Strike 2 voice lines and sound effects, and automatically
triggers Alt+Tab actions during natural game break points.
"""

__version__ = "1.0.0"
__author__ = "CS2 Alt-Tab Team"

# Import main components
from .models import AudioDetection, AppConfig, SoundTemplate
from .logging_config import get_logger, AudioCaptureError, ErrorHandler
from .audio_capture import WASAPICapture, AudioBuffer, AudioDevice
from .threading_manager import ThreadManager, ThreadSafeCounter, ThreadSafeFlag
from .processing_pipeline import ProcessingPipeline, ProcessingChunk, ProcessingResult, BatchProcessor
from .window_manager import WindowManager, WindowInfo
from .alttab_controller import AltTabController, ActionThrottler, KeystrokeSimulator, TriggerResult, TriggerAttempt

__all__ = [
    'AudioDetection', 'AppConfig', 'SoundTemplate',
    'get_logger', 'AudioCaptureError', 'ErrorHandler',
    'WASAPICapture', 'AudioBuffer', 'AudioDevice',
    'ThreadManager', 'ThreadSafeCounter', 'ThreadSafeFlag',
    'ProcessingPipeline', 'ProcessingChunk', 'ProcessingResult', 'BatchProcessor',
    'WindowManager', 'WindowInfo',
    'AltTabController', 'ActionThrottler', 'KeystrokeSimulator', 'TriggerResult', 'TriggerAttempt'
]