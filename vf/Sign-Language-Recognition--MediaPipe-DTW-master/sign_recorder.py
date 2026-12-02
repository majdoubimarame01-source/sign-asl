import pandas as pd
import numpy as np

from utils.dtw import dtw_distances
from models.sign_model import SignModel
from utils.landmark_utils import extract_landmarks


class SignRecorder(object):
    def __init__(self, reference_signs: pd.DataFrame, seq_len=50):
        # Variables for recording
        self.is_recording = False
        self.seq_len = seq_len

        # List of results stored each frame
        self.recorded_results = []

        # DataFrame storing the distances between the recorded sign & all the reference signs from the dataset
        self.reference_signs = reference_signs

    def record(self):
        """
        Initialize sign_distances & start recording
        """
        self.reference_signs["distance"] = 0.0
        self.is_recording = True

    def process_results(self, results):
        """
        If the SignRecorder is in the recording state:
            it stores the landmarks during seq_len frames and then computes the sign distances
        :param results: mediapipe output
        :return: Return the word predicted (blank text if there is no distances)
                & the recording state
        """
        if self.is_recording:
            if len(self.recorded_results) < self.seq_len:
                self.recorded_results.append(results)
            else:
                self.compute_distances()
                print(self.reference_signs[["name", "distance"]].head(10))

        distances = self.reference_signs["distance"].to_numpy(dtype=float)
        if len(distances) == 0 or np.all(distances == 0):
            return "", self.is_recording
        return self._get_sign_predicted(), self.is_recording

    def compute_distances(self):
        """
        Updates the distance column of the reference_signs
        and resets recording variables
        """
        left_hand_list, right_hand_list = [], []
        for results in self.recorded_results:
            _, left_hand, right_hand = extract_landmarks(results)
            left_hand_list.append(left_hand)
            right_hand_list.append(right_hand)

        # Create a SignModel object with the landmarks gathered during recording
        recorded_sign = SignModel(left_hand_list, right_hand_list)

        # Reset recording state
        self.recorded_results = []
        self.is_recording = False

        if not recorded_sign.has_left_hand and not recorded_sign.has_right_hand:
            self.reference_signs["distance"] = np.inf
            return

        # Compute sign similarity with DTW (ascending order)
        self.reference_signs = dtw_distances(recorded_sign, self.reference_signs)

    def _get_sign_predicted(self):
        """Return the label of the nearest DTW reference sign."""
        valid = self.reference_signs[
            np.isfinite(self.reference_signs["distance"].to_numpy(dtype=float))
        ]
        if valid.empty:
            return "Signe inconnu"
        return valid.iloc[0]["name"]
