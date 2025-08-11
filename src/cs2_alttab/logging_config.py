"""
Logging configuration and error handling framework for CS2 Audio Alt-Tab system.

This module provides centralized logging setup and custom exception classes
for consistent error handling throughout the application.
"""

import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Optional
from datetime import datetime


class CS2AltTabError(Exception):
    """Base exception class for CS2 Alt-Tab system errors."""
    pass


class AudioCaptureError(CS2AltTabError):
    """Raised when audio capture operations fail."""
    pass


class SoundRecognitionError(CS2AltTabError):
    """Raised when sound recognition operations fail."""
    pass


class ConfigurationError(CS2AltTabError):
    """Raised when configuration validation or loading fails."""
    pass


class WindowManagementError(CS2AltTabError):
    """Raised when window detection or alt-tab operations fail."""
    pass


class TemplateError(CS2AltTabError):
    """Raised when sound template operations fail."""
    pass


def setup_logging(
    log_level: str = "INFO",
    log_file: Optional[Path] = None,
    max_file_size: int = 10 * 1024 * 1024,  # 10MB
    backup_count: int = 5
) -> logging.Logger:
    """
    Set up logging configuration for the CS2 Alt-Tab system.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional path to log file. If None, logs to console only.
        max_file_size: Maximum size of log file before rotation (bytes)
        backup_count: Number of backup log files to keep
        
    Returns:
        Configured logger instance
    """
    # Create logger
    logger = logging.getLogger('cs2_alttab')
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Clear any existing handlers
    logger.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if log_file specified)
    if log_file:
        # Ensure log directory exists
        log_file.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.handlers.RotatingFileHandler(
            log_file,
            maxBytes=max_file_size,
            backupCount=backup_count,
            encoding='utf-8'
        )
        file_handler.setLevel(getattr(logging, log_level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    # Log startup message
    logger.info("CS2 Alt-Tab logging system initialized")
    logger.info(f"Log level: {log_level}")
    if log_file:
        logger.info(f"Log file: {log_file}")
    
    return logger


def get_logger(name: str = 'cs2_alttab') -> logging.Logger:
    """
    Get a logger instance for the specified module.
    
    Args:
        name: Logger name (typically module name)
        
    Returns:
        Logger instance
    """
    return logging.getLogger(name)


class ErrorHandler:
    """
    Centralized error handling utilities.
    
    Provides methods for consistent error logging, user notification,
    and recovery strategies.
    """
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or get_logger()
    
    def handle_audio_error(self, error: Exception, context: str = "") -> None:
        """Handle audio-related errors with appropriate logging and recovery."""
        error_msg = f"Audio error in {context}: {str(error)}"
        self.logger.error(error_msg, exc_info=True)
        
        if isinstance(error, AudioCaptureError):
            self.logger.warning("Audio capture failed - attempting device fallback")
        else:
            self.logger.error(f"Unexpected audio error: {type(error).__name__}")
    
    def handle_recognition_error(self, error: Exception, context: str = "") -> None:
        """Handle sound recognition errors with appropriate logging."""
        error_msg = f"Recognition error in {context}: {str(error)}"
        self.logger.error(error_msg, exc_info=True)
        
        if isinstance(error, SoundRecognitionError):
            self.logger.warning("Sound recognition failed - continuing monitoring")
        else:
            self.logger.error(f"Unexpected recognition error: {type(error).__name__}")
    
    def handle_config_error(self, error: Exception, context: str = "") -> None:
        """Handle configuration errors with appropriate logging."""
        error_msg = f"Configuration error in {context}: {str(error)}"
        self.logger.error(error_msg, exc_info=True)
        
        if isinstance(error, ConfigurationError):
            self.logger.warning("Configuration invalid - using defaults")
        else:
            self.logger.error(f"Unexpected configuration error: {type(error).__name__}")
    
    def handle_window_error(self, error: Exception, context: str = "") -> None:
        """Handle window management errors with appropriate logging."""
        error_msg = f"Window management error in {context}: {str(error)}"
        self.logger.error(error_msg, exc_info=True)
        
        if isinstance(error, WindowManagementError):
            self.logger.warning("Alt-tab action failed - trying fallback method")
        else:
            self.logger.error(f"Unexpected window error: {type(error).__name__}")
    
    def handle_template_error(self, error: Exception, context: str = "") -> None:
        """Handle template-related errors with appropriate logging."""
        error_msg = f"Template error in {context}: {str(error)}"
        self.logger.error(error_msg, exc_info=True)
        
        if isinstance(error, TemplateError):
            self.logger.warning("Template operation failed - skipping template")
        else:
            self.logger.error(f"Unexpected template error: {type(error).__name__}")
    
    def log_performance_warning(self, operation: str, duration_ms: float, threshold_ms: float) -> None:
        """Log performance warnings when operations exceed thresholds."""
        if duration_ms > threshold_ms:
            self.logger.warning(
                f"Performance warning: {operation} took {duration_ms:.2f}ms "
                f"(threshold: {threshold_ms}ms)"
            )
    
    def log_detection_event(self, sound_name: str, confidence: float, triggered: bool) -> None:
        """Log sound detection events for debugging and monitoring."""
        action = "triggered alt-tab" if triggered else "below threshold"
        self.logger.info(
            f"Detected '{sound_name}' with confidence {confidence:.3f} - {action}"
        )
    
    def log_system_status(self, status: str, details: str = "") -> None:
        """Log system status changes."""
        message = f"System status: {status}"
        if details:
            message += f" - {details}"
        self.logger.info(message)