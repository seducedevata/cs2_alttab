
"""
Tests for the main Application class.

Tests basic control functionality and status display.
"""

import pytest
import tkinter as tk
from unittest.mock import MagicMock, patch

from src.cs2_alttab.main import Application, CustomSoundManager, SettingsWindow


class TestApplication:
    """Test cases for Application functionality."""

    @pytest.fixture
    def app(self):
        """Create Application instance for testing."""
        root = tk.Tk()
        app = Application(master=root)
        yield app
        root.destroy()

    def test_initial_state(self, app):
        """Test the initial state of the application."""
        assert app.status_label["text"] == "Status: Stopped"
        assert app.start_button["state"] == "normal"
        assert app.stop_button["state"] == "disabled"

    def test_start_monitoring(self, app):
        """Test the start_monitoring method."""
        with patch.object(app, 'after') as mock_after:
            app.start_monitoring()
            assert app.status_label["text"] == "Status: Running"
            assert app.start_button["state"] == "disabled"
            assert app.stop_button["state"] == "normal"
            mock_after.assert_called()

    def test_stop_monitoring(self, app):
        """Test the stop_monitoring method."""
        app.start_monitoring()  # Start monitoring first
        app.stop_monitoring()
        assert app.status_label["text"] == "Status: Stopped"
        assert app.start_button["state"] == "normal"
        assert app.stop_button["state"] == "disabled"

    def test_add_log_message(self, app):
        """Test the add_log_message method."""
        app.add_log_message("Test message")
        log_content = app.log_text.get("1.0", "end-1c")
        assert log_content == "Test message"

    def test_process_queue(self, app):
        """Test the process_queue method."""
        app.queue.put("Test queue message")
        app.process_queue()
        log_content = app.log_text.get("1.0", "end-1c")
        assert "Test queue message" in log_content

    def test_process_queue_error(self, app):
        """Test the process_queue method with an error message."""
        with patch.object(app, 'show_error') as mock_show_error:
            app.queue.put(("error", "Test Error", "This is a test error"))
            app.process_queue()
            mock_show_error.assert_called_once_with("Test Error", "This is a test error")

    def test_handle_detection(self, app):
        """Test the handle_detection method."""
        with patch.object(app, 'flash_log') as mock_flash_log:
            app.handle_detection("Test sound", 0.99)
            log_content = app.log_text.get("1.0", "end-1c")
            assert "Detected 'Test sound' with 0.99 confidence" in log_content
            assert "Alt-Tab action triggered" in log_content
            mock_flash_log.assert_called_once()

    def test_flash_log(self, app):
        """Test the flash_log method."""
        with patch.object(app, 'after') as mock_after:
            app.flash_log()
            assert app.log_text.cget("background") == "lightgreen"
            mock_after.assert_called_once()

    def test_open_sound_manager(self, app):
        """Test opening the sound manager window."""
        with patch('src.cs2_alttab.main.CustomSoundManager') as mock_sound_manager:
            app.open_sound_manager()
            mock_sound_manager.assert_called_once_with(app.master)

    def test_open_settings(self, app):
        """Test opening the settings window."""
        with patch('src.cs2_alttab.main.SettingsWindow') as mock_settings_window:
            app.open_settings()
            mock_settings_window.assert_called_once_with(app.master)

    def test_update_performance_metrics(self, app):
        """Test the _update_performance_metrics method."""
        with patch('psutil.Process') as mock_process:
            mock_pid = mock_process.return_value
            mock_pid.cpu_percent.return_value = 12.3
            mock_pid.memory_info.return_value.rss = 12345678

            app.status_label.config(text="Status: Running")
            app._update_performance_metrics()

            assert "CPU: 12.3%" in app.cpu_label["text"]
            assert "Mem: 11.8 MB" in app.mem_label["text"]


class TestCustomSoundManager:
    """Test cases for CustomSoundManager functionality."""

    @pytest.fixture
    def sound_manager(self):
        """Create CustomSoundManager instance for testing."""
        root = tk.Tk()
        sound_manager = CustomSoundManager(master=root)
        yield sound_manager
        root.destroy()

    def test_add_sound(self, sound_manager):
        """Test the add_sound method."""
        with patch('tkinter.filedialog.askopenfilename', return_value="/path/to/sound.wav"):
            sound_manager.add_sound()
            assert sound_manager.custom_sounds_list.size() == 1
            assert sound_manager.custom_sounds_list.get(0) == "sound.wav"

    def test_delete_sound(self, sound_manager):
        """Test the delete_sound method."""
        sound_manager.custom_sounds_list.insert("end", "sound1.wav")
        sound_manager.custom_sounds_list.insert("end", "sound2.wav")
        sound_manager.custom_sounds_list.selection_set(0)
        sound_manager.delete_sound()
        assert sound_manager.custom_sounds_list.size() == 1
        assert sound_manager.custom_sounds_list.get(0) == "sound2.wav"


class TestSettingsWindow:
    """Test cases for SettingsWindow functionality."""

    @pytest.fixture
    def settings_window(self):
        """Create SettingsWindow instance for testing."""
        root = tk.Tk()
        settings_window = SettingsWindow(master=root)
        yield settings_window
        root.destroy()

    def test_save_settings(self, settings_window):
        """Test the save_settings method."""
        with patch.object(settings_window, 'destroy') as mock_destroy:
            settings_window.save_settings()
            mock_destroy.assert_called_once()
