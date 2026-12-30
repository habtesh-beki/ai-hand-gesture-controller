"""MediaPipe Hand Landmarker (video mode) wrapper."""
from dataclasses import dataclass

import cv2
import numpy as np
from mediapipe import Image, ImageFormat
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, MIDDLE_TIP = 0, 4, 5, 8, 9, 12

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]


@dataclass
class Hand:
    image: np.ndarray   # (21, 3) normalised image coordinates
    world: np.ndarray   # (21, 3) metric coordinates, used for hand shape
    label: str          # "Left" or "Right"
    score: float        # MediaPipe handedness confidence


class HandTracker:
    def __init__(self, model_path, max_hands=2, detection=0.6, presence=0.5, tracking=0.5):
        options = vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection,
            min_hand_presence_confidence=presence,
            min_tracking_confidence=tracking,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ms = -1

    def detect(self, bgr, timestamp_s):
        ms = max(int(timestamp_s * 1000), self._last_ms + 1)  # must increase
        self._last_ms = ms
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        result = self._landmarker.detect_for_video(
            Image(image_format=ImageFormat.SRGB, data=rgb), ms)
        hands = []
        for image, world, handed in zip(result.hand_landmarks,
                                        result.hand_world_landmarks, result.handedness):
            hands.append(Hand(
                np.array([[p.x, p.y, p.z] for p in image], dtype=np.float32),
                np.array([[p.x, p.y, p.z] for p in world], dtype=np.float32),
                handed[0].category_name, float(handed[0].score)))
        return hands

    def close(self):
        self._landmarker.close()


class ActiveHandSelector:
    """Keeps following one hand when several are visible."""

    def __init__(self, preferred="any", max_jump=0.25):
        self.preferred, self.max_jump = preferred, max_jump
        self._last = None

    def select(self, hands):
        if not hands:
            return None
        if self._last is not None:
            near = min(hands, key=lambda h: np.linalg.norm(h.image[WRIST, :2] - self._last))
            if np.linalg.norm(near.image[WRIST, :2] - self._last) <= self.max_jump:
                self._last = near.image[WRIST, :2].copy()
                return near
        pool = [h for h in hands if h.label == self.preferred] or hands
        best = max(pool, key=lambda h: np.linalg.norm(
            h.image[MIDDLE_MCP, :2] - h.image[WRIST, :2]))  # closest to camera
        self._last = best.image[WRIST, :2].copy()
        return best

    def reset(self):
        self._last = None
