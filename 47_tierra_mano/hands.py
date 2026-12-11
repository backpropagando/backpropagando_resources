from dataclasses import dataclass

import cv2
import numpy as np

from earth import ASSETS_DIR, download

# Google's hand landmarker: a palm detector + a network that puts 21 points on the hand (Apache 2.0)
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_PATH = ASSETS_DIR / "hand_landmarker.task"

# The 21 points: 0 is the wrist, then 4 points per finger from the knuckle to the tip
WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_KNUCKLE = 0, 4, 8, 9
FINGERS = [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (0, 17, 18, 19, 20)]
PALM = [(5, 9), (9, 13), (13, 17)]
CONNECTIONS = [(a, b) for finger in FINGERS for a, b in zip(finger, finger[1:])] + PALM

ORANGE = (35, 92, 255)  # #FF5C23 in BGR
BLUE = (255, 243, 200)  # #C8F3FF in BGR


@dataclass
class Hand:
    points: np.ndarray  # (21, 3): x and y in pixels, z = depth relative to the wrist (same scale as x)
    side: str  # "Left" or "Right", as the network sees it
    score: float

    @property
    def size(self) -> float:
        """Wrist to middle-finger knuckle: a ruler that grows and shrinks with the hand."""
        return float(np.linalg.norm(self.points[WRIST, :2] - self.points[MIDDLE_KNUCKLE, :2])) + 1e-6

    @property
    def pinch(self) -> float:
        """Thumb tip to index tip, measured in hand sizes (so it works near or far from the camera)."""
        return float(np.linalg.norm(self.points[THUMB_TIP, :2] - self.points[INDEX_TIP, :2])) / self.size

    @property
    def fist(self) -> bool:
        """Closed fist: at least three fingertips are closer to the wrist than their own knuckles are (plus a margin)."""
        wrist = self.points[WRIST, :2]
        tips, knuckles = self.points[[8, 12, 16, 20], :2], self.points[[5, 9, 13, 17], :2]
        folded = np.linalg.norm(tips - wrist, axis=1) < 1.1 * np.linalg.norm(knuckles - wrist, axis=1)
        return int(folded.sum()) >= 3

    @property
    def palm_centre(self) -> np.ndarray:
        return self.points[[0, 5, 9, 13, 17], :2].mean(axis=0)

    @property
    def grab_point(self) -> np.ndarray:
        """Halfway between thumb tip and index tip: where the hand 'holds' the globe."""
        return (self.points[THUMB_TIP, :2] + self.points[INDEX_TIP, :2]) / 2


class HandTracker:
    """Runs MediaPipe's hand landmarker on video frames (CPU is enough, no GPU needed)."""

    def __init__(self, max_hands: int = 2, confidence: float = 0.5) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        model = download(MODEL_URL, MODEL_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=confidence,
            min_hand_presence_confidence=confidence,
            min_tracking_confidence=confidence,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)

    def __call__(self, frame: np.ndarray, timestamp_ms: int) -> list[Hand]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect_for_video(image, timestamp_ms)
        h, w = frame.shape[:2]
        hands = []
        for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
            # The network returns coordinates from 0 to 1; scale them to pixels
            points = np.array([[lm.x * w, lm.y * h, lm.z * w] for lm in landmarks], dtype=np.float32)
            hands.append(Hand(points, handedness[0].category_name, handedness[0].score))
        return hands

    def close(self) -> None:
        self.landmarker.close()


def hand_mask(shape: tuple[int, ...], hands: list[Hand]) -> np.ndarray:
    """Rough silhouette of the hands from the 21 points: thick bones plus the palm (float 0-1, soft edge)."""
    mask = np.zeros(shape[:2], dtype=np.uint8)
    for hand in hands:
        pts = hand.points[:, :2].astype(np.int32)
        width = max(4, int(hand.size * 0.38))
        cv2.fillConvexPoly(mask, cv2.convexHull(pts[[0, 1, 2, 5, 9, 13, 17]]), 255, cv2.LINE_AA)
        for a, b in CONNECTIONS:
            cv2.line(mask, tuple(pts[a]), tuple(pts[b]), 255, width, cv2.LINE_AA)
    return cv2.GaussianBlur(mask, (0, 0), 3).astype(np.float32) / 255.0


def draw_hand(frame: np.ndarray, hand: Hand, pinched: bool, numbers: bool = False) -> None:
    """The skeleton: blue bones, orange joints, thumb and index tips bigger (and filled when pinching)."""
    scale = max(1.0, frame.shape[0] / 720)
    pts = hand.points[:, :2].astype(int)
    for a, b in CONNECTIONS:
        cv2.line(frame, tuple(pts[a]), tuple(pts[b]), BLUE, int(3 * scale), cv2.LINE_AA)
    for i, p in enumerate(pts):
        big = i in (THUMB_TIP, INDEX_TIP)
        r = int((9 if big else 5) * scale)
        cv2.circle(frame, tuple(p), r, ORANGE, -1 if (pinched or not big) else int(2 * scale), cv2.LINE_AA)
        if numbers:
            cv2.putText(frame, str(i), (p[0] + r + 2, p[1] - r), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale,
                        (255, 255, 255), max(1, int(scale)), cv2.LINE_AA)
    if pinched:
        g = hand.grab_point.astype(int)
        cv2.line(frame, tuple(pts[THUMB_TIP]), tuple(pts[INDEX_TIP]), ORANGE, int(3 * scale), cv2.LINE_AA)
        cv2.circle(frame, tuple(g), int(4 * scale), (255, 255, 255), -1, cv2.LINE_AA)
