
"""
Feature indexing for fast template matching.

This module provides a FeatureIndex class that uses a KD-tree for efficient
lookup of audio feature vectors.
"""

import numpy as np
from scipy.spatial import KDTree

class FeatureIndex:
    """
    An index for audio features using a KD-tree for fast lookup.
    """

    def __init__(self, templates=None):
        """
        Initializes the FeatureIndex.

        Args:
            templates: A list of SoundTemplate objects to index.
        """
        self.templates = templates or []
        self.index = None
        self.rebuild_index()

    def rebuild_index(self):
        """
        Rebuilds the KD-tree index from the templates.
        """
        if not self.templates:
            self.index = None
            return

        all_features = []
        for template in self.templates:
            features = template.audio_features.T  # Transpose to (n_frames, n_features)
            all_features.append(features)

        if all_features:
            self.index = KDTree(np.vstack(all_features))

    def add_template(self, template):
        """
        Adds a template to the index and rebuilds it.

        Args:
            template: The SoundTemplate object to add.
        """
        self.templates.append(template)
        self.rebuild_index()

    def remove_template(self, template_name):
        """
        Removes a template from the index and rebuilds it.

        Args:
            template_name: The name of the template to remove.
        """
        self.templates = [t for t in self.templates if t.name != template_name]
        self.rebuild_index()

    def find_nearest(self, features, k=1):
        """
        Finds the nearest neighbors for a set of features.

        Args:
            features: The features to query the index with.
            k: The number of nearest neighbors to find.

        Returns:
            A tuple of (distances, indices) of the nearest neighbors.
        """
        if self.index is None:
            return None, None

        return self.index.query(features, k=k)
