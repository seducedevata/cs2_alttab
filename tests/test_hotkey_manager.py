
"""
Tests for the HotkeyManager class.

Tests hotkey registration, unregistration, and callback handling.
"""

import pytest
from unittest.mock import MagicMock, patch

from src.cs2_alttab.hotkey_manager import HotkeyManager


class TestHotkeyManager:
    """Test cases for HotkeyManager functionality."""

    @pytest.fixture
    def hotkey_manager(self):
        """Create HotkeyManager instance for testing."""
        with patch('keyboard.add_hotkey'), patch('keyboard.remove_hotkey'):
            yield HotkeyManager()

    def test_register_hotkey_success(self, hotkey_manager):
        """Test successful hotkey registration."""
        callback = MagicMock()
        result = hotkey_manager.register_hotkey("ctrl+shift+f1", callback)
        assert result is True
        assert "ctrl+shift+f1" in hotkey_manager._hotkeys

    def test_register_hotkey_already_registered(self, hotkey_manager):
        """Test registering a hotkey that is already registered."""
        callback = MagicMock()
        hotkey_manager.register_hotkey("ctrl+shift+f1", callback)
        result = hotkey_manager.register_hotkey("ctrl+shift+f1", callback)
        assert result is False

    def test_unregister_hotkey_success(self, hotkey_manager):
        """Test successful hotkey unregistration."""
        callback = MagicMock()
        hotkey_manager.register_hotkey("ctrl+shift+f1", callback)
        result = hotkey_manager.unregister_hotkey("ctrl+shift+f1")
        assert result is True
        assert "ctrl+shift+f1" not in hotkey_manager._hotkeys

    def test_unregister_hotkey_not_registered(self, hotkey_manager):
        """Test unregistering a hotkey that is not registered."""
        result = hotkey_manager.unregister_hotkey("ctrl+shift+f1")
        assert result is False

    def test_unregister_all_hotkeys(self, hotkey_manager):
        """Test unregistering all hotkeys."""
        callback1 = MagicMock()
        callback2 = MagicMock()
        hotkey_manager.register_hotkey("ctrl+shift+f1", callback1)
        hotkey_manager.register_hotkey("ctrl+shift+f2", callback2)
        hotkey_manager.unregister_all_hotkeys()
        assert not hotkey_manager._hotkeys

    @patch('keyboard.add_hotkey')
    def test_register_hotkey_api_call(self, mock_add_hotkey, hotkey_manager):
        """Test that the keyboard API is called on hotkey registration."""
        callback = MagicMock()
        hotkey_manager.register_hotkey("ctrl+shift+f1", callback)
        mock_add_hotkey.assert_called_once_with("ctrl+shift+f1", callback)

    @patch('keyboard.remove_hotkey')
    def test_unregister_hotkey_api_call(self, mock_remove_hotkey, hotkey_manager):
        """Test that the keyboard API is called on hotkey unregistration."""
        callback = MagicMock()
        hotkey_manager.register_hotkey("ctrl+shift+f1", callback)
        hotkey_manager.unregister_hotkey("ctrl+shift+f1")
        mock_remove_hotkey.assert_called_once_with("ctrl+shift+f1")
