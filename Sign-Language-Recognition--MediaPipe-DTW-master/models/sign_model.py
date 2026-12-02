from typing import List

import numpy as np

from models.hand_model import HandModel
from config import MAX_FRAMES_PER_VIDEO


class SignModel(object):
    def __init__(
        self, left_hand_list: List[List[float]], right_hand_list: List[List[float]]
    ):
        """
        Params
            x_hand_list: List of all landmarks for each frame of a video
        Args
            has_x_hand: bool; True if x hand is detected in the video, otherwise False
            xh_embedding: ndarray; Array of shape (n_frame, nb_connections * nb_connections)
        """
        self.has_left_hand = np.sum(left_hand_list) != 0
        self.has_right_hand = np.sum(right_hand_list) != 0

        self.lh_embedding = self._get_embedding_from_landmark_list(left_hand_list)
        self.rh_embedding = self._get_embedding_from_landmark_list(right_hand_list)

    @staticmethod
    def _get_embedding_from_landmark_list(
        hand_list: List[List[float]],
    ) -> List[List[float]]:
        """
        Params
            hand_list: List of all landmarks for each frame of a video
        Return
            Array of shape (n_frame, nb_connections * nb_connections) containing
            the feature_vectors of the hand for each frame
        """
        non_empty_frames = [
            frame_idx
            for frame_idx, landmarks in enumerate(hand_list)
            if np.sum(landmarks) != 0
        ]
        if (
            MAX_FRAMES_PER_VIDEO is not None
            and len(non_empty_frames) > MAX_FRAMES_PER_VIDEO
        ):
            selected_positions = np.linspace(
                0,
                len(non_empty_frames) - 1,
                num=MAX_FRAMES_PER_VIDEO,
                dtype=np.int64,
            )
            non_empty_frames = [non_empty_frames[pos] for pos in selected_positions]

        embedding = []
        for frame_idx in non_empty_frames:
            hand_gesture = HandModel(hand_list[frame_idx])
            embedding.append(hand_gesture.feature_vector)
        if not embedding:
            return np.empty((0, 441), dtype=np.float32)
        return np.asarray(embedding, dtype=np.float32)
