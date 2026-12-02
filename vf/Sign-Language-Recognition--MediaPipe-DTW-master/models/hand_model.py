from typing import List

import mediapipe as mp
import numpy as np

# Sorted once for deterministic connection ordering across processes/runs
HAND_CONNECTIONS = tuple(sorted(mp.solutions.holistic.HAND_CONNECTIONS))
_SRC_IDX = np.array([c[0] for c in HAND_CONNECTIONS], dtype=np.int64)
_DST_IDX = np.array([c[1] for c in HAND_CONNECTIONS], dtype=np.int64)


class HandModel(object):
    """
    Params
        landmarks: List of positions
    Args
        connections: Tuple of tuples containing the ids of the two landmarks representing a connection
        feature_vector: 1D array of length nb_connections * nb_connections (441) containing the angles between all connections
    """

    def __init__(self, landmarks: List[float]):
        self.connections = HAND_CONNECTIONS
        landmarks_arr = np.asarray(landmarks, dtype=np.float64).reshape((21, 3))
        self.feature_vector = self._get_feature_vector(landmarks_arr)

    def _get_feature_vector(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Params
            landmarks: numpy array of shape (21, 3)
        Return
            numpy array of length nb_connections * nb_connections containing
            all the angles between the connections
        """
        connections = landmarks[_DST_IDX] - landmarks[_SRC_IDX]
        norms = np.linalg.norm(connections, axis=1, keepdims=True)

        valid = norms[:, 0] > 0
        unit_vecs = np.zeros_like(connections)
        unit_vecs[valid] = connections[valid] / norms[valid]

        cos_angles = np.clip(unit_vecs @ unit_vecs.T, -1.0, 1.0)
        angles = np.arccos(cos_angles)

        # Zero out diagonal (angle of a vector with itself) and zero-length vectors
        np.fill_diagonal(angles, 0.0)
        invalid = ~valid
        if np.any(invalid):
            angles[invalid, :] = 0.0
            angles[:, invalid] = 0.0

        return angles.ravel()
