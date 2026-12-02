import numpy as np
import pandas as pd
from fastdtw import fastdtw

from models.sign_model import SignModel


def dtw_distances(recorded_sign: SignModel, reference_signs: pd.DataFrame):
    """
    Use DTW to compute similarity between the recorded sign & the reference signs

    :param recorded_sign: a SignModel object containing the data gathered during record
    :param reference_signs: pd.DataFrame
                            columns : name, dtype: str
                                      sign_model, dtype: SignModel
                                      distance, dtype: float64
    :return: DataFrame sorted by ascending DTW distance from the recorded sign
    """
    rec_left_hand = recorded_sign.lh_embedding
    rec_right_hand = recorded_sign.rh_embedding

    distances = []
    for ref_sign_model in reference_signs["sign_model"]:
        if (recorded_sign.has_left_hand == ref_sign_model.has_left_hand) and (
            recorded_sign.has_right_hand == ref_sign_model.has_right_hand
        ):
            dist = 0.0
            if recorded_sign.has_left_hand:
                dist += fastdtw(rec_left_hand, ref_sign_model.lh_embedding)[0]
            if recorded_sign.has_right_hand:
                dist += fastdtw(rec_right_hand, ref_sign_model.rh_embedding)[0]
            distances.append(dist)
        else:
            distances.append(np.inf)

    result = reference_signs.copy()
    result["distance"] = distances
    return result.sort_values(by=["distance"])
