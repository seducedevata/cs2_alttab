
"""
End-to-end tests for the CS2 Audio Alt-Tab system.

These tests use recorded CS2 gameplay audio samples to validate the
complete workflow from audio capture to sound detection.
"""

import pytest
import os
import soundfile as sf

from src.cs2_alttab.sound_recognition import SoundRecognitionEngine
from src.cs2_alttab.template_database import TemplateDatabase


@pytest.fixture
def sound_recognition():
    """Create a SoundRecognitionEngine instance for testing."""
    return SoundRecognitionEngine()


@pytest.fixture
def template_database():
    """Create a TemplateDatabase instance for testing."""
    db = TemplateDatabase()
    db.load_default_templates()
    return db


def test_end_to_end_detection(sound_recognition, template_database):
    """Test end-to-end detection with recorded audio samples."""
    test_audio_dir = "test_audio"
    if not os.path.exists(test_audio_dir):
        pytest.skip(f"Test audio directory not found: {test_audio_dir}")

    for filename in os.listdir(test_audio_dir):
        if filename.endswith(".wav"):
            filepath = os.path.join(test_audio_dir, filename)
            audio_data, sample_rate = sf.read(filepath)

            # Set the templates in the sound recognition engine
            sound_recognition.sound_matcher.templates = template_database.templates

            # Recognize the sound
            detection = sound_recognition.recognize(audio_data, sample_rate)

            # The expected sound is the filename without the extension
            expected_sound = os.path.splitext(filename)[0]

            assert detection is not None, f"No detection for {filename}"
            assert detection.sound_name == expected_sound, f"Incorrect detection for {filename}"
