import cv2
import numpy as np
import mediapipe as mp


WHITE_COLOR = (245, 242, 226)
RED_COLOR = (25, 35, 240)

HEIGHT = 600


class WebcamManager(object):
    """Object that displays the Webcam output, draws the landmarks detected and
    outputs the sign prediction
    """

    def __init__(self):
        self.sign_detected = ""

    def update(
        self, frame: np.ndarray, results, sign_detected: str, is_recording: bool
    ):
        self.sign_detected = sign_detected

        # Draw landmarks
        self.draw_landmarks(frame, results)

        WIDTH = int(HEIGHT * len(frame[0]) / len(frame))
        # Resize frame
        frame = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)

        # Flip the image vertically for mirror effect
        frame = cv2.flip(frame, 1)

        # Write result if there is
        frame = self.draw_text(frame, is_recording=is_recording)

        # Chose circle color
        color = WHITE_COLOR
        if is_recording:
            color = RED_COLOR

        # Update the frame
        cv2.circle(frame, (30, 30), 20, color, -1)
        cv2.imshow("OpenCV Feed", frame)

    def draw_text(
        self,
        frame,
        is_recording=False,
        font=cv2.FONT_HERSHEY_COMPLEX,
        font_size=1.15,
        font_thickness=3,
        offset=int(HEIGHT * 0.02),
    ):
        window_w = int(HEIGHT * len(frame[0]) / len(frame))

        if is_recording:
            display_text = "Recording sign..."
            text_color = (255, 255, 255)
        elif self.sign_detected:
            display_text = f"Prediction: {self.sign_detected}"
            text_color = (80, 255, 100)
        else:
            display_text = "Press R to record a sign"
            text_color = (245, 242, 226)

        (text_w, text_h), _ = cv2.getTextSize(
            display_text, font, font_size, font_thickness
        )
        banner_height = int(HEIGHT * 0.14)
        banner_top = HEIGHT - banner_height
        text_x = max(offset, int((window_w - text_w) / 2))
        text_y = banner_top + int((banner_height + text_h) / 2)

        cv2.rectangle(frame, (0, banner_top), (window_w, HEIGHT), (35, 35, 35), -1)
        cv2.putText(
            frame,
            display_text,
            (text_x, text_y),
            font,
            font_size,
            text_color,
            font_thickness,
            cv2.LINE_AA,
        )
        return frame

    @staticmethod
    def draw_landmarks(image, results):
        mp_holistic = mp.solutions.holistic  # Holistic model
        mp_drawing = mp.solutions.drawing_utils  # Drawing utilities

        # Draw left hand connections
        mp_drawing.draw_landmarks(
            image,
            landmark_list=results.left_hand_landmarks,
            connections=mp_holistic.HAND_CONNECTIONS,
            landmark_drawing_spec=mp_drawing.DrawingSpec(
                color=(232, 254, 255), thickness=1, circle_radius=1
            ),
            connection_drawing_spec=mp_drawing.DrawingSpec(
                color=(255, 249, 161), thickness=2, circle_radius=2
            ),
        )
        # Draw right hand connections
        mp_drawing.draw_landmarks(
            image,
            landmark_list=results.right_hand_landmarks,
            connections=mp_holistic.HAND_CONNECTIONS,
            landmark_drawing_spec=mp_drawing.DrawingSpec(
                color=(232, 254, 255), thickness=1, circle_radius=2
            ),
            connection_drawing_spec=mp_drawing.DrawingSpec(
                color=(255, 249, 161), thickness=2, circle_radius=2
            ),
        )
