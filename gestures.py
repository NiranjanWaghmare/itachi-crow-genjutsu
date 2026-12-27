"""Offline MediaPipe tracking, mask stabilization, and jutsu gesture detection."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import mediapipe as mp
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_FILES = ("hand_landmarker.task", "face_landmarker.task", "selfie_segmenter.tflite")

MOUTH = (61, 291, 13, 14, 0, 17, 78, 308, 82, 87, 312, 317)


@dataclass
class Tracking:
    mask: np.ndarray
    bbox: tuple[int, int, int, int]
    face: np.ndarray | None = None
    hands: list[np.ndarray] = field(default_factory=list)
    blink: tuple[float, float] | None = None
    # Render scores in the same order as blink: subject's left, subject's right.
    eye_visibility_blink: tuple[float, float] | None = None

    @property
    def render_blink(self) -> tuple[float, float] | None:
        if self.eye_visibility_blink is not None:
            return self.eye_visibility_blink
        return self.blink


class EyeVisibility:
    """Determine when each eye is closed enough to hide its overlay."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.baseline: list[float | None] = [None, None]
        self.closed = [False, False]

    def update(
        self,
        face: np.ndarray | None,
        blink: tuple[float, float] | None,
        coarse: np.ndarray | None = None,
        dt: float = 1 / 30,
    ) -> tuple[float, float] | None:
        if face is None or len(face) < 478:
            return blink

        ratios = BlinkDetector.openness(face)
        coarse_ratios = (
            BlinkDetector.openness(coarse)
            if coarse is not None and len(coarse) >= 478 else ratios
        )
        result = []
        # BlinkDetector order is the subject's right eye, then left eye.
        for i, score_index in enumerate((1, 0)):
            ratio = ratios[i]
            other = coarse_ratios[i]
            score = float(blink[score_index]) if blink is not None else 0.0
            baseline = self.baseline[i]

            if baseline is None and ratio > 0.12 and score < 0.40:
                baseline = ratio
                self.baseline[i] = ratio

            was_closed = self.closed[i]
            blend_limit = 0.40 if was_closed else 0.50
            closed = blink is not None and score >= blend_limit
            closed = closed or ratio <= (0.075 if was_closed else 0.060)
            closed = closed or other <= (0.070 if was_closed else 0.055)

            if baseline is not None:
                relative_limit = 0.50 if was_closed else 0.42
                # Adapt to each person's normal eye opening. Residual gaps
                # between tracked eyelids can remain after the eye closes.
                if ratio <= baseline * relative_limit:
                    closed = True
                elif other <= baseline * (relative_limit - 0.04):
                    closed = True
                elif (
                    blink is not None
                    and score >= (0.36 if was_closed else 0.42)
                    and min(ratio, other) <= baseline * 0.62
                ):
                    closed = True

            self.closed[i] = bool(closed)
            if (
                not closed
                and ratio > 0.12
                and (blink is None or score < 0.38)
            ):
                if baseline is None:
                    self.baseline[i] = ratio
                else:
                    # Learn wider openings quickly; adapt slowly to gradual changes.
                    rate = 1.5 if ratio > baseline else 0.15
                    alpha = 1.0 - float(np.exp(-rate * min(max(dt, 0.0), 0.2)))
                    self.baseline[i] = baseline + (ratio - baseline) * alpha
            result.append(1.0 if closed else score)

        if blink is None and not any(self.closed):
            return None
        return (result[1], result[0])


def _points(landmarks, width: int, height: int) -> np.ndarray:
    return np.array([(p.x * width, p.y * height) for p in landmarks], dtype=np.float32)


def _segment_distance(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-6:
        return float(np.linalg.norm(point - a))
    t = float(np.clip(np.dot(point - a, ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(point - (a + t * ab)))


def jutsu_pose(face: np.ndarray | None, hands: list[np.ndarray]) -> bool:
    """Index fingertip at the lips, including a two-finger seal across the mouth."""
    if face is None or len(face) < 468:
        return False

    mouth = face[list(MOUTH)]
    center = (face[13] + face[14]) * 0.5
    face_width = float(np.linalg.norm(face[454] - face[234]))
    face_height = float(np.linalg.norm(face[152] - face[10]))
    scale = max(face_width, face_height * 0.72, 1.0)

    for hand in hands:
        if len(hand) < 21:
            continue
        tip = hand[8]
        palm = float(np.linalg.norm(hand[9] - hand[0]))
        if palm < 2:
            continue

        # Reject a closed fist resting near the chin.
        index_extended = (
            np.linalg.norm(hand[8] - hand[0]) > np.linalg.norm(hand[6] - hand[0]) * 1.05
            and np.linalg.norm(hand[8] - hand[5]) > palm * 0.45
        )
        if not index_extended:
            continue

        tip_distance = float(np.min(np.linalg.norm(mouth - tip, axis=1)))
        if tip_distance < scale * 0.20:
            return True

        # In the two-finger seal, fingertips often rise just above the lips
        # while the upper fingers themselves cover the mouth.
        middle_extended = (
            np.linalg.norm(hand[12] - hand[0]) > np.linalg.norm(hand[10] - hand[0]) * 1.05
        )
        if middle_extended:
            together = float(np.linalg.norm(hand[8] - hand[12])) < palm * 0.65
            if together:
                d_index = _segment_distance(center, hand[7], hand[8])
                d_middle = _segment_distance(center, hand[11], hand[12])
                if min(d_index, d_middle) < scale * 0.13:
                    return True
    return False


def shinobi_seal(face: np.ndarray | None, hands: list[np.ndarray]) -> bool:
    """Raised shinobi seal: index and middle fingers together, other fingers folded."""
    up = np.array([0.0, -1.0], dtype=np.float32)
    if face is not None and len(face) >= 468:
        direction = face[10] - face[152]
        length = float(np.linalg.norm(direction))
        if length > 1:
            up = direction / length

    for hand in hands:
        if len(hand) < 21:
            continue
        palm = float(np.linalg.norm(hand[9] - hand[0]))
        if palm < 2:
            continue

        def extended(mcp: int) -> bool:
            pip, dip, tip = mcp + 1, mcp + 2, mcp + 3
            a = hand[pip] - hand[mcp]
            b = hand[tip] - hand[pip]
            denom = float(np.linalg.norm(a) * np.linalg.norm(b))
            if denom < 1e-6:
                return False
            straight = float(a @ b) / denom
            return bool(
                straight > 0.45
                and np.linalg.norm(hand[tip] - hand[0])
                > np.linalg.norm(hand[pip] - hand[0]) * 1.05
                and np.linalg.norm(hand[tip] - hand[mcp]) > palm * 0.48
                and np.linalg.norm(hand[tip] - hand[0])
                > np.linalg.norm(hand[dip] - hand[0])
            )

        def folded(mcp: int) -> bool:
            pip, tip = mcp + 1, mcp + 3
            tip_reach = float(np.linalg.norm(hand[tip] - hand[0]))
            pip_reach = float(np.linalg.norm(hand[pip] - hand[0]))
            finger_reach = float(np.linalg.norm(hand[tip] - hand[mcp]))
            return tip_reach < pip_reach * 1.08 or finger_reach < palm * 0.42

        if not (extended(5) and extended(9) and folded(13) and folded(17)):
            continue
        if float(np.linalg.norm(hand[8] - hand[12])) > palm * 0.70:
            continue

        tips = (hand[8] + hand[12]) * 0.5
        direction = tips - hand[0]
        length = float(np.linalg.norm(direction))
        if length < 1 or float(direction @ up) / length < 0.55:
            continue

        # The seal can be held in front of the face, beside the head, or at chest level.
        if face is not None and len(face) >= 468:
            face_height = max(float(np.linalg.norm(face[10] - face[152])), 1.0)
            height_above_chin = float((tips - face[152]) @ up)
            if height_above_chin < -1.25 * face_height:
                continue
        return True
    return False


class GestureDetector:
    def __init__(self, hold_seconds: float = 0.35, cooldown: float = 1.0):
        self.hold_seconds = hold_seconds
        self.cooldown = cooldown
        self.started: float | None = None
        self.last_seen: float | None = None
        self.latched = False
        self.released_at: float | None = None
        self.blocked_until = 0.0
        self.progress = 0.0

    def suppress(self, now: float) -> None:
        """Require the user to release the gesture before triggering again."""
        self.started = None
        self.last_seen = None
        self.latched = True
        self.released_at = None
        self.blocked_until = now + self.cooldown
        self.progress = 0.0

    def update(self, active: bool, now: float, enabled: bool = True) -> bool:
        if self.latched:
            self.progress = 0.0
            if active:
                self.released_at = None
            else:
                if self.released_at is None:
                    self.released_at = now
                if now - self.released_at >= 0.15 and now >= self.blocked_until:
                    self.latched = False
                    self.released_at = None
            return False

        if not enabled or now < self.blocked_until:
            self.started = None
            self.last_seen = None
            self.progress = 0.0
            return False

        if active:
            if self.started is None:
                self.started = now
            self.last_seen = now
            self.progress = min(1.0, (now - self.started) / self.hold_seconds)
            if now - self.started + 1e-6 >= self.hold_seconds:
                self.suppress(now)
                return True
        elif self.started is not None:
            # Tolerate a single dropped detection without accepting a released pose.
            if self.last_seen is None or now - self.last_seen > 0.08:
                self.started = None
                self.last_seen = None
                self.progress = 0.0
        return False


class BlinkDetector:
    """Detect both eyes closing for a deliberate half-second hold."""

    def __init__(self, hold_seconds: float = 0.5):
        self.hold_seconds = hold_seconds
        self.closed_at: float | None = None
        self.opened_at: float | None = None
        self.triggered = False
        self.baseline: float | None = None
        self.last_time: float | None = None

    def reset(self) -> None:
        self.closed_at = None
        self.opened_at = None
        self.triggered = False
        self.last_time = None

    @staticmethod
    def openness(face: np.ndarray) -> list[float]:
        values = []
        # Outer corner, inner corner, and upper/lower eyelid pairs.
        for outer, inner, pairs in (
            (33, 133, ((160, 144), (159, 145), (158, 153))),
            (263, 362, ((387, 373), (386, 374), (385, 380))),
        ):
            axis = face[inner] - face[outer]
            width = float(np.linalg.norm(axis))
            if width < 2:
                values.append(1.0)
                continue
            normal = np.array([-axis[1], axis[0]], dtype=np.float32) / width
            distance = np.mean([
                abs(float((face[lower] - face[upper]) @ normal))
                for upper, lower in pairs
            ])
            values.append(float(distance) / width)
        return values

    def update(self, tracking: Tracking, now: float, enabled: bool = True) -> str | None:
        """Return 'closed' after the hold and 'opened' when the eyes reopen."""
        if not enabled or tracking.face is None or len(tracking.face) < 478:
            self.reset()
            return None

        if self.last_time is not None and now - self.last_time > 0.4:
            self.reset()
        self.last_time = now

        ratios = self.openness(tracking.face)
        average = float(np.mean(ratios))

        if tracking.blink is not None:
            threshold = 0.45 if self.closed_at is not None else 0.55
            closed = min(tracking.blink) >= threshold
            # Very narrow eyelid openings also indicate a blink.
            closed = closed or max(ratios) < 0.075
            opened = max(tracking.blink) < 0.45 and not closed
        else:
            if self.baseline is None:
                close_at = 0.12
            else:
                close_at = float(np.clip(self.baseline * 0.52, 0.08, 0.18))
            open_at = close_at + 0.025
            if self.closed_at is not None:
                closed = max(ratios) < open_at
            else:
                closed = max(ratios) < close_at
            opened = min(ratios) >= open_at

        if closed:
            self.opened_at = None
            if self.closed_at is None:
                self.closed_at = now
            if not self.triggered and now - self.closed_at + 1e-6 >= self.hold_seconds:
                self.triggered = True
                return "closed"
            return None

        if self.closed_at is not None:
            if opened:
                was_triggered = self.triggered
                self.closed_at = None
                self.triggered = False
                return "opened" if was_triggered else None
            return None

        if opened and average > 0.12:
            if self.baseline is None:
                self.baseline = average
            else:
                self.baseline = 0.95 * self.baseline + 0.05 * average
        return None


class MaskStabilizer:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.previous: np.ndarray | None = None

    def reset(self) -> None:
        self.previous = None

    def update(self, raw: np.ndarray, dt: float) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        raw = np.clip(raw.astype(np.float32, copy=False), 0.0, 1.0)
        # Increase confidence in the interior while retaining soft boundaries.
        current = np.clip((raw - 0.20) / 0.60, 0.0, 1.0)
        current = current * current * (3.0 - 2.0 * current)

        if self.previous is None or self.previous.shape != current.shape:
            smooth = current.copy()
        else:
            dt = float(np.clip(dt, 1 / 120, 0.2))
            diff = np.abs(current - self.previous)
            # Smooth small fluctuations strongly; follow real motion more quickly.
            tau = np.where(diff > 0.35, 0.035, 0.085).astype(np.float32)
            weight = 1.0 - np.exp(-dt / tau)
            smooth = self.previous + (current - self.previous) * weight
        self.previous = smooth.astype(np.float32, copy=False)

        feathered = cv2.GaussianBlur(self.previous, (0, 0), sigmaX=1.6, sigmaY=1.6)
        full = cv2.resize(feathered, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        np.clip(full, 0.0, 1.0, out=full)

        binary = (feathered > 0.5).astype(np.uint8)
        h, w = binary.shape
        # Use projections to ignore tiny isolated speckles.
        cols = np.count_nonzero(binary, axis=0)
        rows = np.count_nonzero(binary, axis=1)
        xs = np.flatnonzero(cols >= max(2, int(h * 0.015)))
        ys = np.flatnonzero(rows >= max(2, int(w * 0.015)))
        if len(xs) and len(ys):
            bbox = (
                int(xs[0] * self.width / w),
                int(ys[0] * self.height / h),
                int(min(self.width, (xs[-1] + 1) * self.width / w)),
                int(min(self.height, (ys[-1] + 1) * self.height / h)),
            )
        else:
            bbox = (
                int(self.width * 0.30),
                int(self.height * 0.15),
                int(self.width * 0.70),
                self.height,
            )
        return full, bbox


class Tracker:
    def __init__(self, width: int = 1280, height: int = 720, internal_width: int = 480):
        missing = [name for name in MODEL_FILES if not (MODEL_DIR / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing bundled MediaPipe models: {', '.join(missing)}. "
                "Restore the models/ directory from the repository."
            )
        self.width = width
        self.height = height
        self.internal_width = internal_width
        self.internal_height = int(round(internal_width * height / width))
        self.stabilizer = MaskStabilizer(width, height)
        self.eye_visibility = EyeVisibility()
        self.last_timestamp = -1
        self.hand_future = None
        self.hand_time = 0.0
        self.latest_hands: list[np.ndarray] = []
        self.latest_hand_time = -1.0
        self.pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="mediapipe")
        self.tasks: list = []

        vision = mp.tasks.vision

        def base(name: str):
            return mp.tasks.BaseOptions(
                model_asset_path=str(MODEL_DIR / name),
                delegate=mp.tasks.BaseOptions.Delegate.CPU,
            )

        try:
            self.hands = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=base("hand_landmarker.task"),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=2,
                    min_hand_detection_confidence=0.5,
                    min_hand_presence_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
            )
            self.tasks.append(self.hands)
            self.face = vision.FaceLandmarker.create_from_options(
                vision.FaceLandmarkerOptions(
                    base_options=base("face_landmarker.task"),
                    running_mode=vision.RunningMode.VIDEO,
                    num_faces=1,
                    output_face_blendshapes=True,
                    min_face_detection_confidence=0.5,
                    min_face_presence_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
            )
            self.tasks.append(self.face)
            # A separate tracker refines the irises on a detailed crop of the face.
            self.face_detail = vision.FaceLandmarker.create_from_options(
                vision.FaceLandmarkerOptions(
                    base_options=base("face_landmarker.task"),
                    running_mode=vision.RunningMode.VIDEO,
                    num_faces=1,
                    min_face_detection_confidence=0.5,
                    min_face_presence_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
            )
            self.tasks.append(self.face_detail)
            self.segmenter = vision.ImageSegmenter.create_from_options(
                vision.ImageSegmenterOptions(
                    base_options=base("selfie_segmenter.tflite"),
                    running_mode=vision.RunningMode.VIDEO,
                    output_confidence_masks=True,
                    output_category_mask=False,
                )
            )
            self.tasks.append(self.segmenter)
        except Exception:
            self.close()
            raise

    def process(
        self,
        frame: np.ndarray,
        now: float,
        dt: float,
        detect_hands: bool = True,
        refine_face: bool = False,
    ) -> Tracking:
        small = cv2.resize(
            frame, (self.internal_width, self.internal_height), interpolation=cv2.INTER_AREA
        )
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        timestamp = max(self.last_timestamp + 1, int(now * 1000))
        self.last_timestamp = timestamp

        def image():
            return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        def segment():
            result = self.segmenter.segment_for_video(image(), timestamp)
            masks = result.confidence_masks
            if not masks:
                return np.zeros((self.internal_height, self.internal_width), np.float32)
            # Single-channel selfie model: person confidence.
            # Two-channel models: background, person.
            index = 1 if len(masks) > 1 else 0
            return np.array(masks[index].numpy_view(), dtype=np.float32, copy=True).squeeze()

        # Hand detection is the slowest model. Run it asynchronously so the
        # video output does not have to wait for it on every frame.
        if self.hand_future is not None and self.hand_future.done():
            result = self.hand_future.result()
            self.latest_hands = [
                _points(h, self.width, self.height) for h in result.hand_landmarks
            ]
            self.latest_hand_time = self.hand_time
            self.hand_future = None

        if detect_hands and self.hand_future is None:
            self.hand_time = now
            self.hand_future = self.pool.submit(
                lambda: self.hands.detect_for_video(image(), timestamp)
            )
        if not detect_hands:
            self.latest_hands = []
            self.latest_hand_time = -1.0

        def detect_face():
            nonlocal blink_scores, coarse_face
            result = self.face.detect_for_video(image(), timestamp)
            if not result.face_landmarks:
                return None
            if result.face_blendshapes:
                scores = {c.category_name: c.score for c in result.face_blendshapes[0]}
                if "eyeBlinkLeft" in scores and "eyeBlinkRight" in scores:
                    blink_scores = (float(scores["eyeBlinkLeft"]), float(scores["eyeBlinkRight"]))
            coarse = _points(result.face_landmarks[0], self.width, self.height)
            if not refine_face:
                return coarse

            lo = coarse[:468].min(axis=0)
            hi = coarse[:468].max(axis=0)
            center = (lo + hi) * 0.5
            side = float(max(hi - lo)) * 1.8
            x0 = max(0, int(np.floor(center[0] - side / 2)))
            y0 = max(0, int(np.floor(center[1] - side / 2)))
            x1 = min(self.width, int(np.ceil(center[0] + side / 2)))
            y1 = min(self.height, int(np.ceil(center[1] + side / 2)))
            if x1 - x0 < 16 or y1 - y0 < 16:
                return coarse

            crop = frame[y0:y1, x0:x1]
            scale = min(1.0, 384.0 / max(crop.shape[:2]))
            if scale < 1.0:
                crop = cv2.resize(
                    crop,
                    (max(1, int(round(crop.shape[1] * scale))),
                     max(1, int(round(crop.shape[0] * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
            detail_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)),
            )
            detail = self.face_detail.detect_for_video(detail_image, timestamp)
            if not detail.face_landmarks:
                return coarse
            refined = _points(detail.face_landmarks[0], x1 - x0, y1 - y0)
            refined += np.array([x0, y0], dtype=np.float32)

            # Reject a mismatched detection and keep the full-frame result.
            if len(refined) < 478 or len(coarse) < 478:
                return coarse
            eye_span = float(np.linalg.norm(coarse[473] - coarse[468]))
            shift = max(
                float(np.linalg.norm(refined[468] - coarse[468])),
                float(np.linalg.norm(refined[473] - coarse[473])),
            )
            if shift > max(4.0, eye_span * 0.18):
                return coarse

            coarse_face = coarse
            return refined

        blink_scores = None
        coarse_face = None

        seg_future = self.pool.submit(segment)
        face_future = self.pool.submit(detect_face)

        raw = seg_future.result()
        face = face_future.result()

        hands = []
        if detect_hands and self.latest_hand_time >= 0 and now - self.latest_hand_time <= 0.15:
            hands = self.latest_hands

        mask, bbox = self.stabilizer.update(raw, dt)
        visibility = self.eye_visibility.update(face, blink_scores, coarse_face, dt)
        return Tracking(
            mask=mask, bbox=bbox, face=face, hands=hands, blink=blink_scores,
            eye_visibility_blink=visibility,
        )

    def close(self) -> None:
        self.pool.shutdown(wait=True)
        for task in self.tasks:
            try:
                task.close()
            except Exception:
                pass
        self.tasks.clear()
