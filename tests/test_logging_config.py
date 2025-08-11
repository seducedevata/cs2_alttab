"""
Unit tests for logging configuration and error handling.

Tests logging setup, custom exceptions, and error handling utilities.
"""

import unittest
import tempfile
import logging
from pathlib import Path
from unittest.mock import patch, MagicMock

from src.cs2_alttab.logging_config import (
    setup_logging, get_logger, ErrorHandler,
    CS2AltTabError, AudioCaptureError, SoundRecognitionError,
    ConfigurationError, WindowManagementError, TemplateError
)


class TestCustomExceptions(unittest.TestCase):
    """Test cases for custom exception classes."""
    
    def test_base_exception(self):
        """Test base CS2AltTabError exception."""
        error = CS2AltTabError("Test error")
        self.assertIsInstance(error, Exception)
        self.assertEqual(str(error), "Test error")
    
    def test_audio_capture_error(self):
        """Test AudioCaptureError exception."""
        error = AudioCaptureError("Audio device not found")
        self.assertIsInstance(error, CS2AltTabError)
        self.assertEqual(str(error), "Audio device not found")
    
    def test_sound_recognition_error(self):
        """Test SoundRecognitionError exception."""
        error = SoundRecognitionError("Template matching failed")
        self.assertIsInstance(error, CS2AltTabError)
        self.assertEqual(str(error), "Template matching failed")
    
    def test_configuration_error(self):
        """Test ConfigurationError exception."""
        error = ConfigurationError("Invalid config value")
        self.assertIsInstance(error, CS2AltTabError)
        self.assertEqual(str(error), "Invalid config value")
    
    def test_window_management_error(self):
        """Test WindowManagementError exception."""
        error = WindowManagementError("Alt-tab failed")
        self.assertIsInstance(error, CS2AltTabError)
        self.assertEqual(str(error), "Alt-tab failed")
    
    def test_template_error(self):
        """Test TemplateError exception."""
        error = TemplateError("Template loading failed")
        self.assertIsInstance(error, CS2AltTabError)
        self.assertEqual(str(error), "Template loading failed")


class TestLoggingSetup(unittest.TestCase):
    """Test cases for logging configuration."""
    
    def setUp(self):
        """Set up test environment."""
        # Clear any existing loggers
        logging.getLogger('cs2_alttab').handlers.clear()
    
    def test_setup_logging_console_only(self):
        """Test logging setup with console handler only."""
        logger = setup_logging(log_level="DEBUG")
        
        self.assertEqual(logger.name, 'cs2_alttab')
        self.assertEqual(logger.level, logging.DEBUG)
        self.assertEqual(len(logger.handlers), 1)
        self.assertIsInstance(logger.handlers[0], logging.StreamHandler)
    
    def test_setup_logging_with_file(self):
        """Test logging setup with file handler."""
        with tempfile.NamedTemporaryFile(suffix='.log', delete=False) as f:
            log_file = Path(f.name)
        
        try:
            logger = setup_logging(log_level="INFO", log_file=log_file)
            
            self.assertEqual(logger.level, logging.INFO)
            self.assertEqual(len(logger.handlers), 2)  # Console + File
            
            # Check file handler exists
            file_handlers = [h for h in logger.handlers if isinstance(h, logging.handlers.RotatingFileHandler)]
            self.assertEqual(len(file_handlers), 1)
            
            # Close file handlers to release file lock
            for handler in logger.handlers:
                if isinstance(handler, logging.handlers.RotatingFileHandler):
                    handler.close()
            
        finally:
            # Clear handlers to release file locks
            logger.handlers.clear()
            if log_file.exists():
                try:
                    log_file.unlink()
                except PermissionError:
                    # File may still be locked on Windows, skip cleanup
                    pass
    
    def test_setup_logging_invalid_level(self):
        """Test logging setup with invalid log level."""
        with self.assertRaises(AttributeError):
            setup_logging(log_level="INVALID")
    
    def test_get_logger(self):
        """Test get_logger function."""
        logger = get_logger('test_module')
        self.assertEqual(logger.name, 'test_module')
        
        # Test default name
        default_logger = get_logger()
        self.assertEqual(default_logger.name, 'cs2_alttab')


class TestErrorHandler(unittest.TestCase):
    """Test cases for ErrorHandler class."""
    
    def setUp(self):
        """Set up test environment."""
        self.mock_logger = MagicMock()
        self.error_handler = ErrorHandler(self.mock_logger)
    
    def test_handle_audio_error(self):
        """Test audio error handling."""
        error = AudioCaptureError("Device not found")
        self.error_handler.handle_audio_error(error, "test_context")
        
        self.mock_logger.error.assert_called_once()
        self.mock_logger.warning.assert_called_once_with(
            "Audio capture failed - attempting device fallback"
        )
    
    def test_handle_recognition_error(self):
        """Test recognition error handling."""
        error = SoundRecognitionError("Template match failed")
        self.error_handler.handle_recognition_error(error, "test_context")
        
        self.mock_logger.error.assert_called_once()
        self.mock_logger.warning.assert_called_once_with(
            "Sound recognition failed - continuing monitoring"
        )
    
    def test_handle_config_error(self):
        """Test configuration error handling."""
        error = ConfigurationError("Invalid threshold")
        self.error_handler.handle_config_error(error, "test_context")
        
        self.mock_logger.error.assert_called_once()
        self.mock_logger.warning.assert_called_once_with(
            "Configuration invalid - using defaults"
        )
    
    def test_handle_window_error(self):
        """Test window management error handling."""
        error = WindowManagementError("Alt-tab failed")
        self.error_handler.handle_window_error(error, "test_context")
        
        self.mock_logger.error.assert_called_once()
        self.mock_logger.warning.assert_called_once_with(
            "Alt-tab action failed - trying fallback method"
        )
    
    def test_handle_template_error(self):
        """Test template error handling."""
        error = TemplateError("Template loading failed")
        self.error_handler.handle_template_error(error, "test_context")
        
        self.mock_logger.error.assert_called_once()
        self.mock_logger.warning.assert_called_once_with(
            "Template operation failed - skipping template"
        )
    
    def test_handle_unexpected_error(self):
        """Test handling of unexpected error types."""
        error = ValueError("Unexpected error")
        self.error_handler.handle_audio_error(error, "test_context")
        
        self.mock_logger.error.assert_called()
        # Should log unexpected error type
        error_calls = self.mock_logger.error.call_args_list
        self.assertTrue(any("Unexpected audio error: ValueError" in str(call) for call in error_calls))
    
    def test_log_performance_warning(self):
        """Test performance warning logging."""
        self.error_handler.log_performance_warning("test_operation", 150.0, 100.0)
        
        self.mock_logger.warning.assert_called_once()
        warning_call = self.mock_logger.warning.call_args[0][0]
        self.assertIn("Performance warning", warning_call)
        self.assertIn("test_operation", warning_call)
        self.assertIn("150.00ms", warning_call)
    
    def test_log_performance_no_warning(self):
        """Test no warning when performance is within threshold."""
        self.error_handler.log_performance_warning("test_operation", 50.0, 100.0)
        
        self.mock_logger.warning.assert_not_called()
    
    def test_log_detection_event_triggered(self):
        """Test logging detection event that triggered action."""
        self.error_handler.log_detection_event("Counter-Terrorists win", 0.85, True)
        
        self.mock_logger.info.assert_called_once()
        info_call = self.mock_logger.info.call_args[0][0]
        self.assertIn("Counter-Terrorists win", info_call)
        self.assertIn("0.850", info_call)
        self.assertIn("triggered alt-tab", info_call)
    
    def test_log_detection_event_not_triggered(self):
        """Test logging detection event that didn't trigger action."""
        self.error_handler.log_detection_event("Test sound", 0.65, False)
        
        self.mock_logger.info.assert_called_once()
        info_call = self.mock_logger.info.call_args[0][0]
        self.assertIn("Test sound", info_call)
        self.assertIn("0.650", info_call)
        self.assertIn("below threshold", info_call)
    
    def test_log_system_status(self):
        """Test system status logging."""
        self.error_handler.log_system_status("RUNNING", "All systems operational")
        
        self.mock_logger.info.assert_called_once()
        info_call = self.mock_logger.info.call_args[0][0]
        self.assertIn("System status: RUNNING", info_call)
        self.assertIn("All systems operational", info_call)
    
    def test_log_system_status_no_details(self):
        """Test system status logging without details."""
        self.error_handler.log_system_status("STOPPED")
        
        self.mock_logger.info.assert_called_once()
        info_call = self.mock_logger.info.call_args[0][0]
        self.assertEqual(info_call, "System status: STOPPED")


if __name__ == '__main__':
    unittest.main()