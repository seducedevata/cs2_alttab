"""
Integration tests for the complete audio monitoring workflow.
"""

import pytest
import tkinter as tk
from unittest.mock import MagicMock, patch

from src.cs2_alttab.main import Application
from src.cs2_alttab.audio_monitor import AudioMonitor
from src.cs2_alttab.models import AudioDetection


class TestIntegration:
    """Test cases for the integration of all components."""

    @pytest.fixture
    def app(self):
        """Create Application instance for testing."""
        with patch('src.cs2_alttab.audio_monitor.WASAPICapture'), \
             patch('src.cs2_alttab.audio_monitor.SoundRecognitionEngine'), \
             patch('src.cs2_alttab.audio_monitor.AltTabController'), \
             patch('src.cs2_alttab.audio_monitor.HotkeyManager'):
            root = tk.Tk()
            app = Application(master=root)
            yield app
            root.destroy()

    def test_full_workflow(self, app):
        """Test the full workflow from audio capture to alt-tab."""
        # Mock the audio capture to return a fake audio chunk
        app.audio_monitor.audio_capture.read.return_value = b'\x00\x01\x02\x03'

        # Mock the sound recognition to return a fake detection
        detection = AudioDetection(sound_name="Test Sound", confidence=0.9)
        app.audio_monitor.sound_recognition.recognize.return_value = detection

        # Start monitoring
        app.start_monitoring()

        # Wait for the UI to process the detection
        app.update()

        # Check that the alt-tab controller was called
        app.audio_monitor.alttab_controller.trigger_alttab.assert_called_once()

        # Check that the UI was updated
        log_content = app.log_text.get("1.0", "end-1c")
        assert "Detected 'Test Sound' with 0.90 confidence" in log_content

        # Stop monitoring
        app.stop_monitoring()

    def test_error_handling(self, app):
        """Test the error handling in the audio monitoring loop."""
        # Mock the audio capture to raise an exception
        app.audio_monitor.audio_capture.read.side_effect = Exception("Test audio error")

        # Start monitoring
        app.start_monitoring()

        # Wait for the UI to process the error
        app.update()

        # Check that the error was displayed
        with patch.object(app, 'show_error') as mock_show_error:
            app.process_queue()
            mock_show_error.assert_called_once_with("Audio Monitoring Error", "Test audio error")

        # Stop monitoring
        app.stop_monitoring()
