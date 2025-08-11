
"""
Main application for the CS2 Audio Alt-Tab system.

This module creates the main application window and orchestrates the
interaction between the different components of the system.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import queue
import threading
import time
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any
import psutil

from .audio_monitor import AudioMonitor
from .settings_manager import SettingsManager
from .audio_device_manager import AudioDeviceManager
from .template_database import TemplateDatabase
from .models import AppConfig, SoundTemplate
from .logging_config import get_logger

logger = get_logger(__name__)

class SettingsWindow(tk.Toplevel):
    """
    A window for managing application settings.
    """
    def __init__(self, master=None, settings_manager: Optional[SettingsManager] = None):
        super().__init__(master)
        self.settings_manager = settings_manager
        self.config = settings_manager.get_config() if settings_manager else AppConfig()
        self.audio_device_manager = AudioDeviceManager()
        
        self.title("Settings")
        self.geometry("500x600")
        self.resizable(False, False)
        
        # Make window modal
        self.transient(master)
        self.grab_set()
        
        self.create_widgets()
        self.load_current_settings()
        
        # Center window
        self.center_window()

    def center_window(self):
        """Center the window on screen."""
        self.update_idletasks()
        x = (self.winfo_screenwidth() // 2) - (self.winfo_width() // 2)
        y = (self.winfo_screenheight() // 2) - (self.winfo_height() // 2)
        self.geometry(f"+{x}+{y}")

    def create_widgets(self):
        # Main frame with scrollbar
        main_frame = ttk.Frame(self, padding="10")
        main_frame.pack(fill="both", expand=True)
        
        # Audio Settings
        audio_frame = ttk.LabelFrame(main_frame, text="Audio Settings", padding="10")
        audio_frame.pack(fill="x", pady=(0, 10))
        
        # Audio device selection
        ttk.Label(audio_frame, text="Audio Device:").grid(row=0, column=0, sticky="w", pady=2)
        self.audio_device_var = tk.StringVar()
        self.audio_device_combobox = ttk.Combobox(audio_frame, textvariable=self.audio_device_var, 
                                                  state="readonly", width=40)
        self.audio_device_combobox.grid(row=0, column=1, sticky="ew", padx=(10, 0), pady=2)
        
        # Refresh devices button
        ttk.Button(audio_frame, text="Refresh", command=self.refresh_audio_devices).grid(
            row=0, column=2, padx=(5, 0), pady=2)
        
        audio_frame.columnconfigure(1, weight=1)
        
        # Detection Settings
        detection_frame = ttk.LabelFrame(main_frame, text="Detection Settings", padding="10")
        detection_frame.pack(fill="x", pady=(0, 10))
        
        # Confidence threshold
        ttk.Label(detection_frame, text="Confidence Threshold:").grid(row=0, column=0, sticky="w", pady=2)
        self.confidence_var = tk.DoubleVar()
        self.confidence_scale = ttk.Scale(detection_frame, from_=0.1, to=1.0, orient="horizontal",
                                         variable=self.confidence_var, length=200)
        self.confidence_scale.grid(row=0, column=1, sticky="ew", padx=(10, 0), pady=2)
        self.confidence_label = ttk.Label(detection_frame, text="0.70")
        self.confidence_label.grid(row=0, column=2, padx=(5, 0), pady=2)
        
        # Update label when scale changes
        self.confidence_scale.configure(command=self.update_confidence_label)
        
        # Throttle delay
        ttk.Label(detection_frame, text="Throttle Delay (ms):").grid(row=1, column=0, sticky="w", pady=2)
        self.throttle_var = tk.IntVar()
        self.throttle_spinbox = ttk.Spinbox(detection_frame, from_=100, to=5000, increment=100,
                                           textvariable=self.throttle_var, width=10)
        self.throttle_spinbox.grid(row=1, column=1, sticky="w", padx=(10, 0), pady=2)
        
        detection_frame.columnconfigure(1, weight=1)
        
        # Trigger Method Settings
        trigger_frame = ttk.LabelFrame(main_frame, text="Alt-Tab Trigger Method", padding="10")
        trigger_frame.pack(fill="x", pady=(0, 10))
        
        self.trigger_method_var = tk.StringVar()
        methods = [
            ("SendInput (Recommended)", "sendinput"),
            ("SetForegroundWindow", "setforeground"),
            ("ShowWindow + SetActiveWindow", "showwindow"),
            ("PostMessage", "postmessage")
        ]
        
        for i, (display_name, value) in enumerate(methods):
            ttk.Radiobutton(trigger_frame, text=display_name, variable=self.trigger_method_var,
                           value=value).grid(row=i, column=0, sticky="w", pady=1)
        
        # Enable fallback methods
        self.fallback_var = tk.BooleanVar()
        ttk.Checkbutton(trigger_frame, text="Enable fallback methods if primary fails",
                       variable=self.fallback_var).grid(row=len(methods), column=0, sticky="w", pady=(10, 0))
        
        # Hotkey Settings
        hotkey_frame = ttk.LabelFrame(main_frame, text="Hotkey Settings", padding="10")
        hotkey_frame.pack(fill="x", pady=(0, 10))
        
        # Suspend/Resume hotkey
        ttk.Label(hotkey_frame, text="Suspend/Resume:").grid(row=0, column=0, sticky="w", pady=2)
        self.suspend_hotkey_var = tk.StringVar()
        self.suspend_hotkey_entry = ttk.Entry(hotkey_frame, textvariable=self.suspend_hotkey_var, width=20)
        self.suspend_hotkey_entry.grid(row=0, column=1, sticky="w", padx=(10, 0), pady=2)
        ttk.Button(hotkey_frame, text="Detect", command=lambda: self.detect_hotkey(self.suspend_hotkey_var)).grid(
            row=0, column=2, padx=(5, 0), pady=2)
        
        # Emergency stop hotkey
        ttk.Label(hotkey_frame, text="Emergency Stop:").grid(row=1, column=0, sticky="w", pady=2)
        self.emergency_hotkey_var = tk.StringVar()
        self.emergency_hotkey_entry = ttk.Entry(hotkey_frame, textvariable=self.emergency_hotkey_var, width=20)
        self.emergency_hotkey_entry.grid(row=1, column=1, sticky="w", padx=(10, 0), pady=2)
        ttk.Button(hotkey_frame, text="Detect", command=lambda: self.detect_hotkey(self.emergency_hotkey_var)).grid(
            row=1, column=2, padx=(5, 0), pady=2)
        
        # Performance Settings
        perf_frame = ttk.LabelFrame(main_frame, text="Performance Settings", padding="10")
        perf_frame.pack(fill="x", pady=(0, 10))
        
        # Feature indexing
        self.indexing_var = tk.BooleanVar()
        ttk.Checkbutton(perf_frame, text="Use KD-tree indexing for faster template matching",
                       variable=self.indexing_var).grid(row=0, column=0, sticky="w", pady=2)
        
        # Max template library size
        ttk.Label(perf_frame, text="Max Template Library Size:").grid(row=1, column=0, sticky="w", pady=2)
        self.max_templates_var = tk.IntVar()
        self.max_templates_spinbox = ttk.Spinbox(perf_frame, from_=10, to=1000, increment=10,
                                                textvariable=self.max_templates_var, width=10)
        self.max_templates_spinbox.grid(row=1, column=1, sticky="w", padx=(10, 0), pady=2)
        
        # Buttons
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill="x", pady=(10, 0))
        
        ttk.Button(button_frame, text="Cancel", command=self.cancel).pack(side="right", padx=(5, 0))
        ttk.Button(button_frame, text="Apply", command=self.apply_settings).pack(side="right")
        ttk.Button(button_frame, text="OK", command=self.save_and_close).pack(side="right", padx=(0, 5))
        
        # Load audio devices
        self.refresh_audio_devices()

    def update_confidence_label(self, value):
        """Update confidence threshold label."""
        self.confidence_label.config(text=f"{float(value):.2f}")

    def refresh_audio_devices(self):
        """Refresh the list of available audio devices."""
        try:
            devices = self.audio_device_manager.enumerate_devices()
            device_names = [f"{device.name} ({device.id})" for device in devices]
            self.audio_device_combobox['values'] = device_names
            
            if device_names and not self.audio_device_var.get():
                self.audio_device_combobox.current(0)
                
        except Exception as e:
            logger.error(f"Failed to refresh audio devices: {e}")
            messagebox.showerror("Error", f"Failed to refresh audio devices: {e}")

    def detect_hotkey(self, var: tk.StringVar):
        """Detect hotkey input."""
        # Simple hotkey detection - in a real implementation, you'd use a more sophisticated method
        result = tk.simpledialog.askstring("Hotkey Detection", 
                                          "Press the desired key combination and click OK\n"
                                          "Example formats: Ctrl+Shift+F1, Alt+Tab, F12")
        if result:
            var.set(result)

    def load_current_settings(self):
        """Load current settings into the form."""
        # Audio device
        current_device = self.config.audio_device_id
        if current_device:
            # Find matching device in combobox
            for i, value in enumerate(self.audio_device_combobox['values']):
                if current_device in value:
                    self.audio_device_combobox.current(i)
                    break
        
        # Detection settings
        self.confidence_var.set(self.config.confidence_threshold)
        self.throttle_var.set(self.config.throttle_delay_ms)
        
        # Trigger method
        self.trigger_method_var.set(self.config.preferred_trigger_method)
        self.fallback_var.set(self.config.enable_fallback_methods)
        
        # Hotkeys
        self.suspend_hotkey_var.set(self.config.suspend_resume_hotkey or "")
        self.emergency_hotkey_var.set(self.config.emergency_stop_hotkey or "")
        
        # Performance
        self.indexing_var.set(self.config.use_feature_indexing)
        self.max_templates_var.set(self.config.max_template_library_size)
        
        # Update confidence label
        self.update_confidence_label(self.confidence_var.get())

    def apply_settings(self):
        """Apply settings without closing window."""
        try:
            # Extract device ID from combobox selection
            device_selection = self.audio_device_var.get()
            device_id = None
            if device_selection and "(" in device_selection:
                device_id = device_selection.split("(")[-1].rstrip(")")
            
            # Update config
            self.config.audio_device_id = device_id
            self.config.confidence_threshold = self.confidence_var.get()
            self.config.throttle_delay_ms = self.throttle_var.get()
            self.config.preferred_trigger_method = self.trigger_method_var.get()
            self.config.enable_fallback_methods = self.fallback_var.get()
            self.config.suspend_resume_hotkey = self.suspend_hotkey_var.get() or None
            self.config.emergency_stop_hotkey = self.emergency_hotkey_var.get() or None
            self.config.use_feature_indexing = self.indexing_var.get()
            self.config.max_template_library_size = self.max_templates_var.get()
            
            # Validate settings
            errors = self.config.validate()
            if errors:
                messagebox.showerror("Validation Error", "\n".join(errors))
                return
            
            # Save settings
            if self.settings_manager:
                self.settings_manager.save_config(self.config)
            
            messagebox.showinfo("Success", "Settings applied successfully!")
            
        except Exception as e:
            logger.error(f"Failed to apply settings: {e}")
            messagebox.showerror("Error", f"Failed to apply settings: {e}")

    def save_and_close(self):
        """Save settings and close window."""
        self.apply_settings()
        self.destroy()

    def cancel(self):
        """Cancel without saving."""
        self.destroy()

class CustomSoundManager(tk.Toplevel):
    """
    A window for managing custom sounds.
    """
    def __init__(self, master=None):
        super().__init__(master)
        self.title("Custom Sound Manager")
        self.geometry("500x400")
        self.create_widgets()

    def create_widgets(self):
        # Custom sounds list
        self.custom_sounds_list = tk.Listbox(self)
        self.custom_sounds_list.pack(fill="both", expand=True, padx=5, pady=5)

        # Buttons
        self.add_button = ttk.Button(self, text="Add Sound", command=self.add_sound)
        self.add_button.pack(side="left", padx=5, pady=5)

        self.record_button = ttk.Button(self, text="Record Sound", command=self.record_sound)
        self.record_button.pack(side="left", padx=5, pady=5)

        self.preview_button = ttk.Button(self, text="Preview Sound", command=self.preview_sound)
        self.preview_button.pack(side="left", padx=5, pady=5)

        self.delete_button = ttk.Button(self, text="Delete Sound", command=self.delete_sound)
        self.delete_button.pack(side="left", padx=5, pady=5)

    def add_sound(self):
        file_path = filedialog.askopenfilename(
            title="Select a sound file",
            filetypes=(("WAV files", "*.wav"), ("MP3 files", "*.mp3"), ("OGG files", "*.ogg"), ("All files", "*.*"))
        )
        if file_path:
            # In a real application, you would process the sound file here.
            sound_name = file_path.split("/")[-1]
            self.custom_sounds_list.insert("end", sound_name)

    def record_sound(self):
        # In a real application, you would implement live audio recording here.
        pass

    def preview_sound(self):
        # In a real application, you would implement sound preview here.
        pass

    def delete_sound(self):
        selected_index = self.custom_sounds_list.curselection()
        if selected_index:
            self.custom_sounds_list.delete(selected_index)

class Application(tk.Frame):
    """
    The main application window.
    """

    def __init__(self, master=None):
        """
        Initializes the application.
        """
        super().__init__(master)
        self.master = master
        self.master.title("CS2 Audio Alt-Tab")
        self.master.geometry("600x500")
        self.pack(fill="both", expand=True)
        self.create_widgets()
        self.queue = queue.Queue()
        self.settings_manager = SettingsManager()
        self.audio_monitor = AudioMonitor(self.settings_manager, self.queue)
        self.after(100, self.process_queue)

    def create_widgets(self):
        """
        Creates the widgets for the application.
        """
        # Main frame
        main_frame = ttk.Frame(self, padding="10")
        main_frame.pack(fill="both", expand=True)

        # Controls frame
        controls_frame = ttk.LabelFrame(main_frame, text="Controls")
        controls_frame.pack(fill="x", padx=5, pady=5)

        self.start_button = ttk.Button(controls_frame, text="Start", command=self.start_monitoring)
        self.start_button.pack(side="left", padx=5, pady=5)

        self.stop_button = ttk.Button(controls_frame, text="Stop", command=self.stop_monitoring, state="disabled")
        self.stop_button.pack(side="left", padx=5, pady=5)

        self.status_label = ttk.Label(controls_frame, text="Status: Stopped")
        self.status_label.pack(side="left", padx=5, pady=5)

        self.settings_button = ttk.Button(controls_frame, text="Settings", command=self.open_settings)
        self.settings_button.pack(side="right", padx=5, pady=5)

        self.manage_sounds_button = ttk.Button(controls_frame, text="Manage Custom Sounds", command=self.open_sound_manager)
        self.manage_sounds_button.pack(side="right", padx=5, pady=5)

        # Audio level frame
        audio_level_frame = ttk.LabelFrame(main_frame, text="Audio Level")
        audio_level_frame.pack(fill="x", padx=5, pady=5)

        self.audio_level_bar = ttk.Progressbar(audio_level_frame, orient="horizontal", length=200, mode="determinate")
        self.audio_level_bar.pack(fill="x", padx=5, pady=5)

        # Log frame
        log_frame = ttk.LabelFrame(main_frame, text="Detection Log")
        log_frame.pack(fill="both", expand=True, padx=5, pady=5)

        self.log_text = tk.Text(log_frame, height=10, width=50, state="disabled", background="white")
        self.log_text.pack(fill="both", expand=True, padx=5, pady=5)

        # Performance frame
        performance_frame = ttk.LabelFrame(main_frame, text="Performance")
        performance_frame.pack(fill="x", padx=5, pady=5)

        self.cpu_label = ttk.Label(performance_frame, text="CPU: 0.0%")
        self.cpu_label.pack(side="left", padx=5, pady=5)

        self.mem_label = ttk.Label(performance_frame, text="Mem: 0.0 MB")
        self.mem_label.pack(side="left", padx=5, pady=5)

    def show_error(self, title, message):
        """
        Displays an error message box.
        """
        messagebox.showerror(title, message)

    def open_settings(self):
        SettingsWindow(self.master)

    def open_sound_manager(self):
        CustomSoundManager(self.master)

    def start_monitoring(self):
        """
        Starts the audio monitoring.
        """
        self.status_label.config(text="Status: Running")
        self.start_button.config(state="disabled")
        self.stop_button.config(state="normal")
        self.add_log_message("Monitoring started.")
        self.audio_monitor.start()
        self._update_performance_metrics()

    def stop_monitoring(self):
        """
        Stops the audio monitoring.
        """
        self.status_label.config(text="Status: Stopped")
        self.start_button.config(state="normal")
        self.stop_button.config(state="disabled")
        self.add_log_message("Monitoring stopped.")
        self.audio_monitor.stop()

    def add_log_message(self, message, tags=None):
        """
        Adds a message to the log.
        """
        self.log_text.config(state="normal")
        self.log_text.insert("end", message + "\n", tags)
        self.log_text.config(state="disabled")
        self.log_text.see("end")

    def _update_audio_level(self):
        """
        Simulates updating the audio level.
        """
        if self.status_label["text"] == "Status: Running":
            import random
            level = random.randint(0, 100)
            self.audio_level_bar["value"] = level
            self.after(100, self._update_audio_level)

    def _update_performance_metrics(self):
        """
        Updates the performance metrics.
        """
        if self.status_label["text"] == "Status: Running":
            pid = psutil.Process()
            cpu_percent = pid.cpu_percent(interval=None)
            mem_info = pid.memory_info()
            mem_mb = mem_info.rss / 1024 / 1024
            self.cpu_label.config(text=f"CPU: {cpu_percent:.1f}%")
            self.mem_label.config(text=f"Mem: {mem_mb:.1f} MB")
            self.after(1000, self._update_performance_metrics)

    def handle_detection(self, sound_name, confidence):
        """
        Handles a sound detection event.
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_message = f"[{timestamp}] Detected '{sound_name}' with {confidence:.2f} confidence."
        self.add_log_message(log_message, ("detection",))
        self.add_log_message("  -> Alt-Tab action triggered.", ("action",))
        self.flash_log()

    def flash_log(self, count=4):
        """
        Flashes the log background to indicate a detection.
        """
        if count > 0:
            current_color = self.log_text.cget("background")
            new_color = "white" if current_color == "lightgreen" else "lightgreen"
            self.log_text.config(background=new_color)
            self.after(500, lambda: self.flash_log(count - 1))

    def process_queue(self):
        """
        Processes messages from the queue to update the UI.
        """
        try:
            message = self.queue.get_nowait()
            if isinstance(message, tuple) and len(message) == 2:
                sound_name, confidence = message
                self.handle_detection(sound_name, confidence)
            elif isinstance(message, tuple) and len(message) == 3 and message[0] == "error":
                _, title, msg = message
                self.show_error(title, msg)
            else:
                self.add_log_message(message)
        except queue.Empty:
            pass
        finally:
            self.after(100, self.process_queue)

if __name__ == "__main__":
    root = tk.Tk()
    app = Application(master=root)
    app.log_text.tag_config("detection", foreground="blue")
    app.log_text.tag_config("action", foreground="green")
    app.mainloop()
