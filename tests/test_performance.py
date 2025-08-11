
"""
Performance tests for the SoundMatcher class.

Compares the performance of linear vs. indexed template matching.
"""

import pytest
import numpy as np
import time

from src.cs2_alttab.sound_matching import SoundMatcher, MatchingConfig
from src.cs2_alttab.models import SoundTemplate
from src.cs2_alttab.feature_extraction import AudioFeatureExtractor


@pytest.fixture
def sound_matcher():
    """Create a SoundMatcher instance for testing."""
    return SoundMatcher()


@pytest.fixture
def audio_data():
    """Create some sample audio data for testing."""
    return np.random.rand(22050 * 2)  # 2 seconds of audio


def create_dummy_template(name, num_frames=100):
    """Create a dummy SoundTemplate for testing."""
    return SoundTemplate(
        name=name,
        audio_features=np.random.rand(44, num_frames),
        sample_rate=22050,
        duration_ms=num_frames * 23,
    )


def test_matching_performance(sound_matcher, audio_data):
    """Test the performance of the sound matching."""
    num_templates = [10, 50, 100, 200]
    results = {}

    for n in num_templates:
        # Add n templates to the matcher
        for i in range(n):
            sound_matcher.add_template(create_dummy_template(f"template_{i}"))

        # Time the linear matching
        start_time = time.time()
        sound_matcher.match_audio(audio_data)
        linear_time = time.time() - start_time

        # Time the indexed matching
        sound_matcher.feature_index.rebuild_index()
        start_time = time.time()
        sound_matcher.match_audio(audio_data)
        indexed_time = time.time() - start_time

        results[n] = {"linear": linear_time, "indexed": indexed_time}

        # Clear templates for the next run
        sound_matcher.templates = {}
        sound_matcher._template_features_cache = {}
        sound_matcher.feature_index = FeatureIndex()

    print("\nPerformance Results (seconds):")
    for n, times in results.items():
        print(f"  {n} templates: Linear={times['linear']:.4f}s, Indexed={times['indexed']:.4f}s")

    # Assert that indexed matching is faster for a large number of templates
    if 200 in results:
        assert results[200]["indexed"] < results[200]["linear"]

