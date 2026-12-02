import os
import pickle as pkl

import cv2
import mediapipe as mp
import numpy as np

from config import DATASET_DIR, MAX_FRAMES_PER_VIDEO, VIDEOS_DIR
from utils.mediapipe_utils import mediapipe_detection


def landmark_to_array(mp_landmark_list):
    """Return a np array of size (nb_keypoints x 3)"""
    keypoints = []
    for landmark in mp_landmark_list.landmark:
        keypoints.append([landmark.x, landmark.y, landmark.z])
    return np.nan_to_num(keypoints)


def extract_landmarks(results):
    """Extract pose and hand landmarks and convert them to lists.
    If pose or a hand doesn't appear, return an array of zeros.

    :param results: mediapipe object that contains the 3D position of all keypoints
    :return: Three lists corresponding to pose (99), left_hand (63), right_hand (63)
    """
    pose = np.zeros(99).tolist()
    if results.pose_landmarks:
        pose = landmark_to_array(results.pose_landmarks).reshape(99).tolist()

    left_hand = np.zeros(63).tolist()
    if results.left_hand_landmarks:
        left_hand = landmark_to_array(results.left_hand_landmarks).reshape(63).tolist()

    right_hand = np.zeros(63).tolist()
    if results.right_hand_landmarks:
        right_hand = (
            landmark_to_array(results.right_hand_landmarks).reshape(63).tolist()
        )
    return pose, left_hand, right_hand


def save_landmarks_from_video(
    video_name_or_path,
    sign_name=None,
    video_id=None,
    dataset_dir=DATASET_DIR,
    videos_dir=VIDEOS_DIR,
    max_frames=MAX_FRAMES_PER_VIDEO,
):
    """Extract MediaPipe Holistic landmarks from a video and save them as pickle files."""
    if sign_name is None or video_id is None:
        # Backward compatibility for "<sign>-<id>" format
        video_id = os.path.splitext(os.path.basename(video_name_or_path))[0]
        sign_name = video_id.split("-")[0]
        video_path = os.path.join(videos_dir, sign_name, video_id + ".mp4")
    else:
        video_path = video_name_or_path

    if not os.path.exists(video_path):
        print(f"[WARN] Video not found: {video_path}")
        return False

    landmark_list = {"pose": [], "left_hand": [], "right_hand": []}

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[WARN] Unable to open video: {video_path}")
        cap.release()
        return False

    if max_frames is not None and max_frames < 1:
        cap.release()
        raise ValueError("max_frames must be at least 1 or None")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames is not None and frame_count > max_frames:
        sampled_frame_indices = set(
            np.linspace(0, frame_count - 1, num=max_frames, dtype=np.int64).tolist()
        )
    else:
        sampled_frame_indices = None

    with mp.solutions.holistic.Holistic(
        min_detection_confidence=0.5, min_tracking_confidence=0.5
    ) as holistic:
        frame_index = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            if sampled_frame_indices is None or frame_index in sampled_frame_indices:
                _, results = mediapipe_detection(frame, holistic)
                pose, left_hand, right_hand = extract_landmarks(results)
                landmark_list["pose"].append(pose)
                landmark_list["left_hand"].append(left_hand)
                landmark_list["right_hand"].append(right_hand)
            frame_index += 1
    cap.release()

    if len(landmark_list["left_hand"]) == 0:
        print(f"[WARN] Empty/unreadable frames in video: {video_path}")
        return False

    data_path = os.path.join(dataset_dir, sign_name, video_id)
    os.makedirs(data_path, exist_ok=True)

    save_array(
        landmark_list["pose"], os.path.join(data_path, f"pose_{video_id}.pickle")
    )
    save_array(
        landmark_list["left_hand"], os.path.join(data_path, f"lh_{video_id}.pickle")
    )
    save_array(
        landmark_list["right_hand"], os.path.join(data_path, f"rh_{video_id}.pickle")
    )
    return True


def save_array(arr, path):
    with open(path, "wb") as file:
        pkl.dump(arr, file)


def load_array(path):
    with open(path, "rb") as file:
        arr = pkl.load(file)
    return np.array(arr)
