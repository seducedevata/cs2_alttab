
"""
Global hotkey management for the CS2 Audio Alt-Tab system.

This module provides functionality for registering, unregistering, and handling
global hotkeys for suspend/resume and emergency stop functionality.
"""

import logging
from typing import Callable, Dict, Optional
import threading
import keyboard

logger = logging.getLogger(__name__)

class HotkeyManager:
    """
    Manages global hotkeys for the application.
    """

    def __init__(self):
        """
        Initializes the HotkeyManager.
        """
        self._hotkeys: Dict[str, Callable] = {}
        self._stop_event = threading.Event()

    def register_hotkey(self, hotkey: str, callback: Callable[[], None]) -> bool:
        """
        Registers a global hotkey.

        Args:
            hotkey: The hotkey string (e.g., "Ctrl+Shift+F1").
            callback: The function to call when the hotkey is pressed.

        Returns:
            True if the hotkey was registered successfully, False otherwise.
        """
        if hotkey in self._hotkeys:
            logger.warning(f"Hotkey '{hotkey}' is already registered.")
            return False

        try:
            keyboard.add_hotkey(hotkey, callback)
            self._hotkeys[hotkey] = callback
            logger.info(f"Hotkey '{hotkey}' registered.")
            return True
        except Exception as e:
            logger.error(f"Failed to register hotkey '{hotkey}': {e}")
            return False

    def unregister_hotkey(self, hotkey: str) -> bool:
        """
        Unregisters a global hotkey.

        Args:
            hotkey: The hotkey string to unregister.

        Returns:
            True if the hotkey was unregistered successfully, False otherwise.
        """
        if hotkey not in self._hotkeys:
            logger.warning(f"Hotkey '{hotkey}' is not registered.")
            return False

        try:
            keyboard.remove_hotkey(hotkey)
            del self._hotkeys[hotkey]
            logger.info(f"Hotkey '{hotkey}' unregistered.")
            return True
        except Exception as e:
            logger.error(f"Failed to unregister hotkey '{hotkey}': {e}")
            return False

    def unregister_all_hotkeys(self):
        """
        Unregisters all registered hotkeys.
        """
        for hotkey in list(self._hotkeys.keys()):
            self.unregister_hotkey(hotkey)

    def start(self):
        """
        Starts the hotkey listener.
        """
        # The keyboard library runs in its own thread, so we don't need to manage our own.
        logger.info("Hotkey listener started.")


    def stop(self):
        """
        Stops the hotkey listener.
        """
        self.unregister_all_hotkeys()
        logger.info("Hotkey listener stopped.")
