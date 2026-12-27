"""Animation timeline and vectorized compositing for the crow genjutsu."""

from __future__ import annotations

import math
from enum import Enum

import cv2
import numpy as np

from gestures import Tracking
from sprites import generate_sprites, make_rinnegan, make_sky, periodic_noise

EFFECT_DURATION = 6.05
LOOP_DURATION = 9.5


class Stage(str, Enum):
    IDLE = "IDLE"
    ACTIVATE = "GENJUTSU ACTIVATE"
    DISSOLVE = "CROW SWARM & DISSOLVE"
    VANISHED = "VANISHED"
    REASSEMBLE = "REASSEMBLE & RESET"


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def ramp(t: float, start: float, end: float) -> float:
    x = clamp((t - start) / (end - start))
    return x * x * (3.0 - 2.0 * x)


def mix(a: np.ndarray, b: np.ndarray, amount: float) -> np.ndarray:
    """Linear blend from a to b."""
    if amount <= 0.0:
        return a
    if amount >= 1.0:
        return b
    return cv2.addWeighted(a, 1.0 - amount, b, amount, 0.0)


def overlay_premultiplied(layer: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Composite a uint8 premultiplied BGRA layer over a BGR image."""
    alpha = cv2.extractChannel(layer, 3)
    inverse = cv2.bitwise_not(alpha)
    attenuated = cv2.multiply(background, cv2.merge((inverse, inverse, inverse)), scale=1.0 / 255.0)
    return cv2.add(attenuated, cv2.cvtColor(layer, cv2.COLOR_BGRA2BGR))


def composite(foreground: np.ndarray, background: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    alpha = np.ascontiguousarray(alpha, dtype=np.float32)
    inverse = cv2.subtract(1.0, alpha)
    return cv2.blendLinear(foreground, background, alpha, inverse)


class Animation:
    def __init__(self, loop: bool = False):
        self.loop = loop
        self.stage = Stage.IDLE
        self.started_at: float | None = None
        self.elapsed = 0.0
        self.next_loop_at: float | None = None

    @property
    def active(self) -> bool:
        return self.stage != Stage.IDLE

    def start(self, now: float) -> None:
        self.started_at = now
        self.elapsed = 0.0
        self.stage = Stage.ACTIVATE
        self.next_loop_at = None

    def reset(self) -> None:
        self.stage = Stage.IDLE
        self.started_at = None
        self.elapsed = 0.0
        self.next_loop_at = None

    def set_time(self, elapsed: float) -> None:
        self.elapsed = max(0.0, elapsed)
        t = self.elapsed
        if t < 1.5:
            self.stage = Stage.ACTIVATE
        elif t < 2.8:
            self.stage = Stage.DISSOLVE
        elif t < 5.0:
            self.stage = Stage.VANISHED
        elif t < EFFECT_DURATION:
            self.stage = Stage.REASSEMBLE
        else:
            self.stage = Stage.IDLE

    def update(self, now: float) -> str | None:
        """Advance the clock. Returns 'finished' or 'restarted' on transitions."""
        if self.started_at is not None:
            elapsed = now - self.started_at
            if elapsed < EFFECT_DURATION:
                self.set_time(elapsed)
                return None
            started = self.started_at
            self.reset()
            if self.loop:
                self.next_loop_at = started + LOOP_DURATION
            event = "finished"
        else:
            event = None

        if self.loop and self.next_loop_at is not None and now >= self.next_loop_at:
            self.start(now)
            return "restarted"
        return event

    def toggle_loop(self, now: float) -> None:
        self.loop = not self.loop
        self.next_loop_at = None
        if self.loop and not self.active:
            self.next_loop_at = now + (LOOP_DURATION - EFFECT_DURATION)


# Face mesh contours ordered around each eye opening.
EYES = (
    (468, (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7)),
    (473, (263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249)),
)


def _eyelid_curve(points: np.ndarray, origin: np.ndarray,
                  horizontal: np.ndarray, down: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Evaluate a smooth curve through the tracked points of one eyelid."""
    relative = points - origin
    xs = relative @ horizontal
    ys = relative @ down
    order = np.argsort(xs)
    xs = xs[order].astype(np.float32)
    ys = ys[order].astype(np.float32)
    # Keep the horizontal coordinates strictly increasing.
    for i in range(1, len(xs)):
        if xs[i] <= xs[i - 1]:
            xs[i] = xs[i - 1] + 1e-3

    slopes = np.diff(ys) / np.diff(xs)
    tangents = np.empty_like(ys)
    tangents[0] = slopes[0]
    tangents[-1] = slopes[-1]
    for i in range(1, len(xs) - 1):
        a, b = slopes[i - 1], slopes[i]
        tangents[i] = 0.0 if a * b <= 0 else 2.0 * a * b / (a + b)

    q = np.clip(samples, xs[0], xs[-1])
    idx = np.clip(np.searchsorted(xs, q, side="right") - 1, 0, len(xs) - 2)
    width = xs[idx + 1] - xs[idx]
    t = (q - xs[idx]) / width
    t2 = t * t
    t3 = t2 * t
    return (
        (2 * t3 - 3 * t2 + 1) * ys[idx]
        + (t3 - 2 * t2 + t) * width * tangents[idx]
        + (-2 * t3 + 3 * t2) * ys[idx + 1]
        + (t3 - t2) * width * tangents[idx + 1]
    ).astype(np.float32)


class EffectRenderer:
    def __init__(self, width: int = 1280, height: int = 720, crow_count: int = 160, seed: int = 13):
        if not 45 <= crow_count <= 250:
            raise ValueError("crow_count must be between 45 and 250")
        self.width = width
        self.height = height
        self.crow_count = crow_count
        self.seed = seed
        self.sprites = generate_sprites()
        self.sky_w, self.sky_h = width // 2, height // 2
        self.sky = make_sky(self.sky_w, self.sky_h)

        # Premultiplied sprites avoid fringes when rotating and scaling.
        self.crows = [self._premultiply(s) for s in self.sprites.crows]

        # Distant crows retain the same crisp black silhouette.
        self.crows_far = list(self.crows)
        self.crow_variants = [
            [self._premultiply(s) for s in variant]
            for variant in self.sprites.crow_variants
        ]

        self.feather_sprites = [self._premultiply(s) for s in self.sprites.feathers]
        self.iris = self.sprites.sharingan
        self.mangekyo_iris = self.sprites.mangekyo
        self.mangekyo = False
        self.rinnegan = False
        self.rinnegan_iris = make_rinnegan()
        self.tsukuyomi = None
        self._open_iris: dict[int, dict] = {}

        self.cloud_layers = []
        for color, alpha, speed in (
            (self.sky.clouds_far, self.sky.far_alpha, 9.0),
            (self.sky.clouds_near, self.sky.near_alpha, -17.0),
        ):
            packed = np.dstack(
                [color.astype(np.float32) * alpha[..., None], alpha * 255.0]
            ).round().astype(np.uint8)
            tiled = np.concatenate([packed, packed], axis=1)
            self.cloud_layers.append((tiled, speed))

        rng = np.random.default_rng(seed)
        noise = periodic_noise(self.sky_h, self.sky_w, rng, scale=12)
        yy = np.linspace(0, 1, self.sky_h, dtype=np.float32)[:, None]
        field = 0.68 * noise + 0.32 * (1.0 - yy)
        lo, hi = float(field.min()), float(field.max())
        field = ((field - lo) / (hi - lo)).astype(np.float32)
        self.dissolve_field = cv2.resize(field, (width, height), interpolation=cv2.INTER_LINEAR)

        self.speed_lines = self._make_speed_lines()
        self.bbox = (width * 0.3, height * 0.15, width * 0.7, float(height))
        self._init_particles()

    def _make_speed_lines(self) -> list[np.ndarray]:
        rng = np.random.default_rng(self.seed + 90)
        h, w = self.sky_h, self.sky_w
        frames = []
        for _ in range(4):
            alpha = np.zeros((h, w), np.uint8)
            for _ in range(65):
                angle = rng.uniform(0, 2 * np.pi)
                inner = rng.uniform(0.38, 0.72)
                outer = inner + rng.uniform(0.25, 0.65)
                spread = rng.uniform(0.0015, 0.006)
                pts = []
                for r, a in ((inner, angle), (outer, angle - spread), (outer, angle + spread)):
                    pts.append((
                        w * 0.5 + math.cos(a) * w * r,
                        h * 0.46 + math.sin(a) * h * r * 1.25,
                    ))
                cv2.fillConvexPoly(
                    alpha, np.round(pts).astype(np.int32), int(rng.integers(70, 180)), cv2.LINE_AA
                )
            layer = np.zeros((h, w, 4), np.uint8)
            layer[:, :, 3] = alpha
            layer[:, :, 0] = (alpha * 0.08).astype(np.uint8)
            layer[:, :, 1] = (alpha * 0.04).astype(np.uint8)
            layer[:, :, 2] = (alpha * 0.12).astype(np.uint8)
            frames.append(layer)
        return frames

    @staticmethod
    def _premultiply(sprite: np.ndarray) -> np.ndarray:
        out = sprite.astype(np.float32)
        alpha = out[:, :, 3:4] / 255.0
        out[:, :, :3] *= alpha
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)

    def _init_particles(self) -> None:
        rng = np.random.default_rng(self.seed)
        n = self.crow_count
        self.depth = rng.uniform(0.0, 1.0, n).astype(np.float32)
        variant_rng = np.random.default_rng(self.seed + 101)
        self.crow_variant = np.arange(n, dtype=np.int32) % len(self.crow_variants)
        variant_rng.shuffle(self.crow_variant)
        self.order = np.argsort(self.depth)
        self.origin = np.column_stack(
            [rng.uniform(0.12, 0.88, n), rng.uniform(0.08, 0.88, n)]
        ).astype(np.float32)

        angles = np.linspace(0, 2 * np.pi, n, endpoint=False) + rng.uniform(-0.18, 0.18, n)
        rng.shuffle(angles)
        self.direction = np.column_stack([np.cos(angles), np.sin(angles)]).astype(np.float32)
        self.distance = rng.uniform(0.65, 1.15, n).astype(np.float32)
        self.curve = rng.choice([-1.0, 1.0], n).astype(np.float32) * rng.uniform(0.3, 1.0, n)
        self.delay = rng.uniform(0.0, 0.16, n).astype(np.float32)
        # Natural wing beats remain readable at the camera's frame rate.
        self.flap_rate = rng.uniform(3.5, 5.0, n).astype(np.float32)
        self.phase = rng.uniform(0, 1, n).astype(np.float32)
        scale = self.width / 1280.0
        # Many small distant crows and a few larger ones give the flock depth.
        self.crow_size = ((32 + 148 * self.depth**2.0) * scale).astype(np.float32)

        f = 44
        self.f_origin = np.column_stack(
            [rng.uniform(0.05, 0.95, f), rng.uniform(0.05, 0.85, f)]
        ).astype(np.float32)
        self.f_delay = rng.uniform(0.0, 0.48, f).astype(np.float32)
        self.f_vx = rng.uniform(-150, 150, f).astype(np.float32) * scale
        self.f_vy = rng.uniform(-150, -20, f).astype(np.float32) * scale
        self.f_terminal = rng.uniform(65, 135, f).astype(np.float32) * scale
        self.f_amp = rng.uniform(15, 48, f).astype(np.float32) * scale
        self.f_freq = rng.uniform(1.5, 3.2, f).astype(np.float32)
        self.f_phase = rng.uniform(0, 2 * np.pi, f).astype(np.float32)
        self.f_angle = rng.uniform(0, 360, f).astype(np.float32)
        self.f_spin = rng.uniform(-100, 100, f).astype(np.float32)
        self.f_size = rng.uniform(25, 55, f).astype(np.float32) * scale

    def begin(self, tracking: Tracking) -> None:
        self.bbox = tuple(float(v) for v in tracking.bbox)

    def render_sky(self, t: float) -> np.ndarray:
        out = self.sky.base.copy()
        h, w = self.sky_h, self.sky_w
        for tiled, speed in self.cloud_layers:
            offset = (t * speed) % w
            matrix = np.array([[1, 0, -offset], [0, 1, 0]], dtype=np.float32)
            layer = cv2.warpAffine(
                tiled, matrix, (w, h), flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            out = overlay_premultiplied(layer, out)
        strength = 0.0
        if 0.08 <= t < 0.65:
            strength = 0.65 * math.sin(math.pi * (t - 0.08) / 0.57)
        elif 1.85 <= t < 2.55:
            strength = math.sin(math.pi * (t - 1.85) / 0.70)
        if strength > 0.01:
            lines = self.speed_lines[int(t * 12) % len(self.speed_lines)]
            lines = cv2.multiply(lines, (strength,) * 4)
            out = overlay_premultiplied(lines, out)
        return cv2.resize(out, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

    def draw_sprite(
        self,
        dst: np.ndarray,
        sprite: np.ndarray,
        x: float,
        y: float,
        size: float,
        angle: float = 0.0,
        opacity: float = 1.0,
        flip: bool = False,
        squash: float = 1.0,
    ) -> None:
        if opacity <= 0.01 or size < 2:
            return
        sh, sw = sprite.shape[:2]
        scale = size / sw
        a = math.radians(angle)
        c, s = math.cos(a), math.sin(a)
        sx = scale * squash * (-1.0 if flip else 1.0)
        sy = size / sh
        m00, m01 = c * sx, -s * sy
        m10, m11 = s * sx, c * sy
        cx, cy = (sw - 1) * 0.5, (sh - 1) * 0.5

        # Transform only the occupied part of the sprite.
        if not hasattr(self, "_sprite_bounds"):
            self._sprite_bounds = {}
        cached = self._sprite_bounds.get(id(sprite))
        if cached is None or cached[0] is not sprite:
            bx, by, bw, bh = cv2.boundingRect(cv2.extractChannel(sprite, 3))
            corners = (
                (bx - 1 - cx, by - 1 - cy),
                (bx + bw - cx, by - 1 - cy),
                (bx - 1 - cx, by + bh - cy),
                (bx + bw - cx, by + bh - cy),
            )
            cached = (sprite, corners)
            self._sprite_bounds[id(sprite)] = cached

        xs = [m00 * px + m01 * py for px, py in cached[1]]
        ys = [m10 * px + m11 * py for px, py in cached[1]]
        x0 = max(0, int(math.floor(x + min(xs))) - 1)
        y0 = max(0, int(math.floor(y + min(ys))) - 1)
        x1 = min(self.width, int(math.ceil(x + max(xs))) + 2)
        y1 = min(self.height, int(math.ceil(y + max(ys))) + 2)
        if x1 <= x0 or y1 <= y0:
            return

        matrix = np.array(
            [
                [m00, m01, x - x0 - m00 * cx - m01 * cy],
                [m10, m11, y - y0 - m10 * cx - m11 * cy],
            ],
            dtype=np.float32,
        )
        warped = cv2.warpAffine(
            sprite,
            matrix,
            (x1 - x0, y1 - y0),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        if opacity < 0.999:
            warped = cv2.multiply(warped, (opacity, opacity, opacity, opacity))
        roi = dst[y0:y1, x0:x1]
        roi[:] = overlay_premultiplied(warped, roi)

    @staticmethod
    def locate_pupil(
        frame: np.ndarray,
        center: np.ndarray,
        radius: float,
        contour: np.ndarray,
    ) -> np.ndarray:
        """Make a small correction toward the dark pupil in the full-size frame."""
        h, w = frame.shape[:2]
        pad = int(math.ceil(radius * 1.6 + 2))
        x0 = max(0, int(math.floor(float(center[0]))) - pad)
        y0 = max(0, int(math.floor(float(center[1]))) - pad)
        x1 = min(w, int(math.ceil(float(center[0]))) + pad + 1)
        y1 = min(h, int(math.ceil(float(center[1]))) + pad + 1)
        if x1 - x0 < 3 or y1 - y0 < 3:
            return center.copy()

        patch = frame[y0:y1, x0:x1]
        zoom = 3
        up = cv2.resize(patch, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray = cv2.GaussianBlur(gray, (0, 0), 1.2)

        yy, xx = np.mgrid[0:up.shape[0], 0:up.shape[1]].astype(np.float32)
        xx = (xx + 0.5) / zoom - 0.5 + x0
        yy = (yy + 0.5) / zoom - 0.5 + y0
        mask = np.zeros(gray.shape, np.uint8)
        pts = (contour - [x0, y0] + 0.5) * zoom - 0.5
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)

        d2 = (xx - center[0]) ** 2 + (yy - center[1]) ** 2
        region = (mask > 0) & (d2 <= (radius * 0.95) ** 2)
        if np.count_nonzero(region) < 8:
            return center.copy()

        lo, hi = np.percentile(gray[region], [10, 85])
        if hi - lo < 18:
            return center.copy()

        darkness = np.clip((hi - gray) / (hi - lo), 0, 1)
        weights = darkness ** 3 * np.exp(-d2 / (2 * (radius * 0.55) ** 2)) * region
        total = float(weights.sum())
        if total < 1e-5:
            return center.copy()

        found = np.array(
            [float((weights * xx).sum()) / total, float((weights * yy).sum()) / total],
            dtype=np.float32,
        )
        delta = (found - center) * 0.65
        length = float(np.linalg.norm(delta))
        limit = radius * 0.22
        if length > limit:
            delta *= limit / length
        return (center + delta).astype(np.float32)

    @staticmethod
    def fit_iris_width(
        frame: np.ndarray,
        center: np.ndarray,
        rx: float,
        ry: float,
        horizontal: np.ndarray,
        vertical: np.ndarray,
    ) -> float:
        """Estimate the visible iris boundary from contrast with the eye whites."""
        distances = np.linspace(0, rx * 1.35, 28, dtype=np.float32)
        offsets = np.array([-0.20, 0.0, 0.20], dtype=np.float32) * ry
        profiles = []
        for side in (-1.0, 1.0):
            points = (
                center[None, None, :]
                + side * distances[None, :, None] * horizontal[None, None, :]
                + offsets[:, None, None] * vertical[None, None, :]
            )
            gray = cv2.remap(
                frame,
                points[..., 0].astype(np.float32),
                points[..., 1].astype(np.float32),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            ).astype(np.float32)
            lum = gray[..., 0] * 0.114 + gray[..., 1] * 0.587 + gray[..., 2] * 0.299
            profiles.append(np.median(lum, axis=0))

        inner = float(np.median(np.concatenate([p[distances <= rx * 0.45] for p in profiles])))
        outer_values = np.concatenate([p[distances >= rx * 0.85] for p in profiles])
        outer = float(np.percentile(outer_values, 75))
        if outer - inner < 25:
            return 0.88

        threshold = inner + 0.48 * (outer - inner)
        boundaries = []
        for profile in profiles:
            boundary = rx
            for j in range(1, len(distances)):
                if distances[j] < rx * 0.40:
                    continue
                if profile[j] >= threshold:
                    prev = float(profile[j - 1])
                    cur = float(profile[j])
                    fraction = (threshold - prev) / max(cur - prev, 1e-5)
                    boundary = float(distances[j - 1] + clamp(fraction) * (distances[j] - distances[j - 1]))
                    break
            boundaries.append(boundary)

        # Use the narrower side conservatively so the overlay stays off the whites.
        fitted = 0.65 * min(boundaries) + 0.35 * max(boundaries)
        return clamp(fitted / rx, 0.62, 1.0)

    def draw_eyes(
        self,
        frame: np.ndarray,
        face: np.ndarray | None,
        intensity: float,
        t: float,
        blink_scores: tuple[float, float] | None = None,
    ) -> np.ndarray:
        if face is None or len(face) < 478 or intensity <= 0.001:
            return frame
        out = frame.copy()

        for iris_index, contour_ids in EYES:
            contour = face[list(contour_ids)]
            landmark = face[iris_index]
            iris_ring = face[iris_index + 1 : iris_index + 5]
            axis = contour[8] - contour[0]
            eye_width = float(np.linalg.norm(axis))
            if eye_width < 2:
                continue

            horizontal = axis / eye_width
            vertical = np.array([-horizontal[1], horizontal[0]], dtype=np.float32)
            relative = iris_ring - landmark
            rx = float(np.ptp(relative @ horizontal)) * 0.5
            ry = float(np.ptp(relative @ vertical)) * 0.5
            measured = float(np.mean(np.linalg.norm(relative - relative.mean(axis=0), axis=1)))
            if rx < 0.5 or ry < 0.5:
                rx = ry = measured
            # Keep the overlay within the tracked iris.
            rx = min(rx, eye_width * 0.25)
            ry = min(ry, eye_width * 0.25)
            if rx < 0.75 or ry < 0.75:
                continue

            upper_lid = contour[:9]
            lower_lid = np.concatenate([contour[8:], contour[:1]], axis=0)
            upper = (contour[3] + contour[4] + contour[5]) / 3.0
            lower = (contour[11] + contour[12] + contour[13]) / 3.0

            # Use the face orientation to distinguish the upper and lower lids,
            # including when the eyelids meet or cross during a blink.
            face_down = face[152] - face[10]
            if float(np.linalg.norm(face_down)) < 1:
                face_down = lower - upper
            down = vertical.copy()
            if float(down @ face_down) < 0:
                down = -down

            openness = float((lower - upper) @ down) / eye_width
            # Closed eyelids often retain a small gap between their landmarks.
            # Hide the overlay completely once either signal indicates closure.
            cutoff = 0.070
            if blink_scores is not None and len(blink_scores) == 2:
                # Blendshape order: subject's left eye (473), right eye (468).
                score = float(blink_scores[1] if iris_index == 468 else blink_scores[0])
                if score >= 0.50:
                    continue
                cutoff = 0.050 + 0.030 * ramp(score, 0.30, 0.45)
            blink = clamp((openness - cutoff) / 0.015)
            strength = intensity * blink
            if strength <= 0.001:
                continue

            center = self.locate_pupil(frame, landmark, max(rx, ry), contour)
            # Dark eyelashes can pull the pupil estimate when the eye narrows.
            partial = 1.0 - ramp(openness, 0.12, 0.23)
            center = (center * (1.0 - partial) + landmark * partial).astype(np.float32)

            fit = self.fit_iris_width(frame, center, rx, ry, horizontal, vertical)
            if partial > 0:
                # Sample along the remaining opening between the eyelids.
                middle = (upper + lower) * 0.5
                offset = float((middle - center) @ down)
                sample_center = (center + down * offset * partial).astype(np.float32)
                narrow_fit = self.fit_iris_width(
                    frame, sample_center, rx, max(0.5, ry * (1.0 - 0.75 * partial)),
                    horizontal, vertical,
                )
                fit = fit * (1.0 - partial) + narrow_fit * partial
            rx *= fit
            ry *= fit

            # Preserve each eye's open-iris size during a partial blink.
            # Its own eyelids cover the iris without shrinking the circle.
            state = self._open_iris.get(iris_index)
            current_size = np.array([rx / eye_width, ry / eye_width], dtype=np.float32)
            eye_score = 0.0
            if blink_scores is not None and len(blink_scores) == 2:
                eye_score = float(blink_scores[1 if iris_index == 468 else 0])
            if state is None:
                self._open_iris[iris_index] = {
                    "size": current_size,
                    "openness": openness,
                    "time": t,
                }
            elif openness >= state["openness"] * 0.88 and eye_score < 0.35:
                if t != state["time"]:
                    state["size"] = state["size"] * 0.65 + current_size * 0.35
                    state["openness"] = state["openness"] * 0.9 + openness * 0.1
                    state["time"] = t
            else:
                rx = float(state["size"][0]) * eye_width
                ry = float(state["size"][1]) * eye_width

            # Both eyes become Rinnegan, covering the whole eye opening.
            is_rinnegan = self.rinnegan
            if is_rinnegan:
                rx = ry = eye_width * 0.72

            pad = int(math.ceil(max(rx, ry) * 2.0 + 3))
            x0 = max(0, int(math.floor(float(center[0]))) - pad)
            y0 = max(0, int(math.floor(float(center[1]))) - pad)
            x1 = min(self.width, int(math.ceil(float(center[0]))) + pad + 1)
            y1 = min(self.height, int(math.ceil(float(center[1]))) + pad + 1)
            if is_rinnegan:
                # Only render the area occupied by the eye opening.
                x0 = max(x0, int(math.floor(float(contour[:, 0].min()))) - 2)
                y0 = max(y0, int(math.floor(float(contour[:, 1].min()))) - 2)
                x1 = min(x1, int(math.ceil(float(contour[:, 0].max()))) + 3)
                y1 = min(y1, int(math.ceil(float(contour[:, 1].max()))) + 3)

            if x1 - x0 < 2 or y1 - y0 < 2:
                continue

            pw, ph = x1 - x0, y1 - y0
            zoom = 2 if is_rinnegan else 4
            iris_sprite = self.mangekyo_iris if self.mangekyo else self.iris
            if is_rinnegan:
                iris_sprite = self.rinnegan_iris
            size = iris_sprite.shape[0]
            source_center = (size - 1) * 0.5

            theta = math.atan2(float(horizontal[1]), float(horizontal[0]))
            spin = math.radians((15.0 if is_rinnegan else 35.0) * t)
            orient = np.array(
                [[math.cos(theta), -math.sin(theta)],
                 [math.sin(theta), math.cos(theta)]],
                dtype=np.float32,
            )
            rotate = np.array(
                [[math.cos(spin), -math.sin(spin)],
                 [math.sin(spin), math.cos(spin)]],
                dtype=np.float32,
            )
            # Rotate the pattern inside an ellipse fitted to the actual iris.
            linear = orient @ np.diag([rx, ry]).astype(np.float32) @ rotate
            linear *= zoom / (size * 0.5)
            target = (center - [x0, y0] + 0.5) * zoom - 0.5
            translation = target - linear @ np.array([source_center, source_center], np.float32)
            matrix = np.column_stack([linear, translation]).astype(np.float32)

            warped = cv2.warpAffine(
                iris_sprite,
                matrix,
                (pw * zoom, ph * zoom),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0, 0),
            )

            # Clip the iris to the smooth curves of the current upper and lower eyelids.
            lid_y, lid_x = np.mgrid[0:ph * zoom, 0:pw * zoom].astype(np.float32)
            lid_x = (lid_x + 0.5) / zoom - 0.5 + x0 - float(contour[0, 0])
            lid_y = (lid_y + 0.5) / zoom - 0.5 + y0 - float(contour[0, 1])
            along = lid_x * horizontal[0] + lid_y * horizontal[1]
            across = lid_x * down[0] + lid_y * down[1]
            top = _eyelid_curve(upper_lid, contour[0], horizontal, down, along)
            bottom = _eyelid_curve(lower_lid, contour[0], horizontal, down, along)

            gap = np.maximum(bottom - top, 0.0)
            # Stay just inside the lash line while preserving narrow visible openings.
            inset = np.minimum(max(0.45, eye_width * 0.012), gap * 0.15)
            distance = np.minimum(across - (top + inset), (bottom - inset) - across)
            lid_alpha = np.clip(distance * zoom + 0.5, 0.0, 1.0)
            lid_alpha *= ((along >= 0.0) & (along <= eye_width) & (gap > 0.0))

            # Premultiply before downsampling so transparent texture edges stay clean.
            high_alpha = warped[:, :, 3].astype(np.float32) / 255.0
            high_alpha *= lid_alpha
            alpha = cv2.resize(high_alpha, (pw, ph), interpolation=cv2.INTER_AREA)
            premult = cv2.resize(
                warped[:, :, :3].astype(np.float32) * high_alpha[..., None],
                (pw, ph),
                interpolation=cv2.INTER_AREA,
            )
            iris_color = premult / np.maximum(alpha[..., None], 1e-5)

            roi = out[y0:y1, x0:x1]
            original = roi.astype(np.float32)
            luminance = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

            # Match the iris to the lighting around the eye.
            ambient = float(np.median(luminance))
            lighting = clamp(0.86 + 0.35 * ambient, 0.86, 1.08)
            iris_color *= lighting

            gy, gx = np.mgrid[0:ph * zoom, 0:pw * zoom].astype(np.float32)
            dx = (gx + 0.5) / zoom - 0.5 + x0 - float(center[0])
            dy = (gy + 0.5) / zoom - 0.5 + y0 - float(center[1])
            u = (dx * horizontal[0] + dy * horizontal[1]) / rx
            v = (dx * vertical[0] + dy * vertical[1]) / ry

            # The upper eyelid casts a soft shadow across the top of the iris.
            upper_shadow = np.clip((-v - 0.15) / 0.85, 0, 1)
            shadow = cv2.resize(1.0 - 0.20 * upper_shadow, (pw, ph), interpolation=cv2.INTER_AREA)
            iris_color *= shadow[..., None]

            # Preserve the camera's actual corneal highlights.
            inside = alpha > 0.65
            baseline = float(np.median(luminance[inside])) if np.any(inside) else ambient
            threshold = max(0.30, baseline + 0.12)
            natural = np.clip((luminance - threshold) / max(0.22, 0.85 - threshold), 0, 1)
            natural = natural * natural * (3.0 - 2.0 * natural)

            # Fixed catchlights stay in place while the Sharingan pattern rotates.
            primary = np.exp(-0.5 * (((u + 0.34) / 0.16) ** 2 + ((v + 0.36) / 0.13) ** 2))
            secondary = np.exp(-0.5 * (((u - 0.38) / 0.10) ** 2 + ((v - 0.40) / 0.08) ** 2))
            natural_strength = float(np.max(natural[inside])) if np.any(inside) else 0.0
            synthetic = 0.82 * primary * (1.0 - 0.65 * natural_strength) + 0.28 * secondary
            synthetic = cv2.resize(synthetic, (pw, ph), interpolation=cv2.INTER_AREA)

            if is_rinnegan:
                # Keep the Rinnegan purple across the sclera, retaining only
                # small highlights near the center of the eye.
                central = np.clip(1.0 - np.sqrt(u * u + v * v) / 0.30, 0.0, 1.0)
                natural *= cv2.resize(central, (pw, ph), interpolation=cv2.INTER_AREA)
                synthetic *= 0.45

            reflection_color = np.array([225, 232, 238], dtype=np.float32) * clamp(
                0.78 + 0.35 * ambient, 0.78, 1.0
            )
            syn = synthetic[..., None]
            iris_color = iris_color * (1 - syn) + reflection_color * syn

            nat = (natural * 0.95)[..., None]
            preserved = np.maximum(original, luminance[..., None] * 255.0 * 0.92)
            iris_color = iris_color * (1 - nat) + preserved * nat

            a = (alpha * strength * (0.97 if is_rinnegan else 0.94))[..., None]
            result = original * (1 - a) + iris_color * a
            out[y0:y1, x0:x1] = np.clip(np.rint(result), 0, 255).astype(np.uint8)

        return out

    def dissolve_mask(self, progress: float) -> tuple[np.ndarray, np.ndarray | None]:
        if progress <= 0:
            return np.ones((self.height, self.width), np.float32), None
        if progress >= 1:
            return np.zeros((self.height, self.width), np.float32), None
        softness = 0.14
        threshold = progress * (1.0 + softness)
        alpha = (self.dissolve_field - threshold + softness) * (1.0 / softness)
        np.clip(alpha, 0.0, 1.0, out=alpha)
        edge = 4.0 * alpha * (1.0 - alpha)
        return alpha, edge

    def _crow_positions(self, t: float, returning: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x0, y0, x1, y1 = self.bbox
        bw, bh = max(x1 - x0, 80.0), max(y1 - y0, 80.0)
        center = np.array([(x0 + x1) * 0.5, y0 + bh * 0.45], dtype=np.float32)

        if not returning:
            u = np.clip((t - 1.5 - self.delay) / (1.3 - self.delay), 0, 1)
            travel = 0.42 * (1.0 - (1.0 - u) ** 2) + 0.58 * u ** 1.7
            opacity = np.clip((t - 1.5 - self.delay * 0.5) / 0.12, 0, 1)
            opacity *= np.clip((2.8 - t) / 0.22, 0, 1)
        else:
            u = np.clip((t - 5.0 - self.delay * 0.4) / (0.88 - self.delay * 0.4), 0, 1)
            travel = (1.0 - u) ** 1.45
            opacity = np.full(
                self.crow_count,
                ramp(t, 5.0, 5.12) * (1.0 - ramp(t, 5.80, 6.0)),
                dtype=np.float32,
            )

        # Crows emerge from different parts of the body and fly outward
        # along gentle curves.
        dx, dy = self.direction[:, 0], self.direction[:, 1]
        side = np.where(dx >= 0, 1.0, -1.0)
        start = np.column_stack([
            x0 + self.origin[:, 0] * bw,
            y0 + self.origin[:, 1] * bh,
        ]).astype(np.float32)

        horizontal = side * (0.40 + 0.60 * np.abs(dx))
        vertical = dy * 0.90
        reach = self.distance * self.width * 0.62
        # Stagger distances so the flock spreads naturally across the frame.
        spread = travel * (0.65 + 0.70 * self.origin[:, 1])
        pos = start.copy()
        pos[:, 0] += horizontal * spread * reach
        pos[:, 1] += vertical * spread * reach * 0.72
        pos[:, 1] -= np.sin(np.pi * travel) * self.height * (0.06 + 0.05 * self.curve)

        # Small vertical undulation synchronized with wing beats.
        pos[:, 1] += np.sin(2 * np.pi * (t * self.flap_rate + self.phase)) * 2.0
        return pos.astype(np.float32), opacity.astype(np.float32), travel.astype(np.float32)

    def draw_crows(self, frame: np.ndarray, t: float, layer: str = "all") -> None:
        if 1.5 <= t < 2.8:
            returning = False
        elif 5.0 <= t < 6.0:
            returning = True
        else:
            return

        key = (t, returning, self.bbox)
        cached = getattr(self, "_crow_cache", None)
        if cached is not None and cached[0] == key:
            pos, opacity, travel = cached[1]
        else:
            pos, opacity, travel = self._crow_positions(t, returning)
            self._crow_cache = (key, (pos, opacity, travel))
        count = len(self.crows)

        for i in self.order:
            behind = self.depth[i] < 0.38
            if layer == "back" and not behind:
                continue
            if layer == "front" and behind:
                continue
            if opacity[i] <= 0.01:
                continue

            # Keep each bird facing a consistent direction throughout its flight.
            dx, dy = float(self.direction[i, 0]), float(self.direction[i, 1])
            flip = dx < 0
            pitch = math.degrees(math.atan2(dy * 0.65, 0.40 + 0.60 * abs(dx)))
            pitch = clamp(pitch * 0.65, -18.0, 18.0)
            if returning:
                flip = not flip
                pitch = -pitch
            angle = -pitch if flip else pitch

            flap = int(((t * self.flap_rate[i] + self.phase[i]) % 1.0) * count)
            size = float(self.crow_size[i])
            if not returning:
                appear = 0.75 + 0.25 * ramp(t, 1.5, 1.72)
                size *= appear * (1.0 + 0.15 * float(travel[i]) * float(self.depth[i]))
            else:
                size *= 0.80 + 0.20 * float(travel[i])

            variant = int(self.crow_variant[i])
            sprite = self.crow_variants[variant][flap]
            crow_angle = angle
            if variant == 3:
                # Tilt the diving crows toward their direction of flight.
                crow_angle = 28 if not flip else -28
            self.draw_sprite(
                frame,
                sprite,
                float(pos[i, 0]),
                float(pos[i, 1]),
                size,
                angle=crow_angle,
                opacity=float(opacity[i]),
                flip=flip,
            )

    def crows_visible(self, t: float) -> bool:
        """Whether any clearly visible crow is inside the current frame."""
        if 1.5 <= t < 2.8:
            returning = False
        elif 5.0 <= t < 6.0:
            returning = True
        else:
            return False
        pos, opacity, _ = self._crow_positions(t, returning)
        visible = (
            (opacity > 0.10)
            & (pos[:, 0] >= 0) & (pos[:, 0] < self.width)
            & (pos[:, 1] >= 0) & (pos[:, 1] < self.height)
        )
        return bool(np.any(visible))

    def draw_feathers(self, frame: np.ndarray, t: float) -> None:
        if t < 1.65 or t >= 5.45:
            return
        x0, y0, x1, y1 = self.bbox
        age = t - (1.65 + self.f_delay)
        active = age >= 0
        a = np.maximum(age, 0)
        drag = 2.2
        decay = 1.0 - np.exp(-drag * a)

        bx = x0 + self.f_origin[:, 0] * (x1 - x0)
        by = y0 + self.f_origin[:, 1] * (y1 - y0)
        sway_phase = self.f_freq * a + self.f_phase
        x = bx + self.f_vx * decay / drag + self.f_amp * (
            np.sin(sway_phase) - np.sin(self.f_phase)
        )
        y = (
            by
            + self.f_terminal * a
            + (self.f_vy - self.f_terminal) * decay / drag
        )
        fade_out = 1.0 - ramp(t, 5.0, 5.45)
        for i in np.flatnonzero(active):
            opacity = min(1.0, float(a[i]) / 0.12) * fade_out
            angle = (
                float(self.f_angle[i])
                + float(self.f_spin[i]) * float(a[i])
                + 28.0 * math.sin(float(sway_phase[i]))
            )
            # Foreshortening simulates a feather tumbling in 3D.
            tumble = math.cos(float(a[i]) * float(self.f_freq[i]) + float(self.f_phase[i]))
            squash = 0.30 + 0.70 * abs(tumble)
            self.draw_sprite(
                frame,
                self.feather_sprites[int(i) % len(self.feather_sprites)],
                float(x[i]),
                float(y[i]),
                float(self.f_size[i]),
                angle=angle,
                opacity=opacity,
                squash=squash,
            )

    def refine_mask(self, frame: np.ndarray, tracking: Tracking) -> np.ndarray:
        """Create a solid, feathered mask of the person in the current frame."""
        w, h = self.sky_w, self.sky_h
        mask = cv2.resize(tracking.mask, (w, h), interpolation=cv2.INTER_AREA)

        # Make the person fully opaque, including thin areas such as hands
        # and fingers, so the dark sky cannot show through their skin.
        solid = np.clip((mask - 0.12) / 0.43, 0.0, 1.0)
        refined = solid * solid * (3.0 - 2.0 * solid)

        scale = np.array([w / self.width, h / self.height], np.float32)
        protected = np.zeros((h, w), np.uint8)
        if tracking.face is not None and len(tracking.face) >= 468:
            pts = tracking.face[:468] * scale
            hull = cv2.convexHull(np.round(pts).astype(np.int32))
            cv2.fillConvexPoly(protected, hull, 255, cv2.LINE_AA)

        for hand in tracking.hands:
            if len(hand) < 21:
                continue
            pts = np.round(hand * scale).astype(np.int32)
            palm_size = float(np.linalg.norm(pts[9] - pts[0]))
            thickness = max(3, int(round(palm_size * 0.24)))
            palm = cv2.convexHull(pts[[0, 1, 2, 5, 9, 13, 17]])
            cv2.fillConvexPoly(protected, palm, 255, cv2.LINE_AA)
            for chain in ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12),
                          (13, 14, 15, 16), (17, 18, 19, 20)):
                cv2.polylines(
                    protected, [pts[list(chain)]], False, 255, thickness, cv2.LINE_AA
                )
                for j in chain:
                    cv2.circle(protected, tuple(int(v) for v in pts[j]),
                               max(1, thickness // 2), 255, -1, cv2.LINE_AA)

        refined = np.maximum(refined, protected.astype(np.float32) / 255.0)
        refined = cv2.GaussianBlur(refined.astype(np.float32), (3, 3), 0.6)
        return cv2.resize(refined, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

    def rim_light(self, alpha: np.ndarray) -> np.ndarray:
        """Thin red backlight along the upper-right contour of the person."""
        w, h = self.sky_w, self.sky_h
        small = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA)
        shifted = cv2.warpAffine(
            small,
            np.array([[1, 0, -3], [0, 1, 3]], np.float32),
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        rim = np.clip(small - shifted, 0, 1)
        rim = cv2.GaussianBlur(rim, (3, 3), 0.7)
        light = rim[..., None] * np.array([4, 10, 40], np.float32)
        light = cv2.resize(light.astype(np.uint8), (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        return light

    def apply_tsukuyomi(
        self, frame: np.ndarray, tracking: Tracking, amount: float, t: float
    ) -> np.ndarray:
        """Replace the background while preserving the person's live colors."""
        if amount <= 0.0:
            return frame
        if self.tsukuyomi is None:
            from tsukuyomi import TsukuyomiBackground

            self.tsukuyomi = TsukuyomiBackground(self.width, self.height)
        background = self.tsukuyomi.render(t)
        mask = self.refine_mask(frame, tracking)
        if amount < 1.0:
            mask = mask + (1.0 - mask) * (1.0 - amount)
        return composite(frame, background, mask)

    def render(
        self,
        frame: np.ndarray,
        tracking: Tracking,
        animation: Animation,
    ) -> np.ndarray:
        stage = animation.stage
        if stage == Stage.IDLE:
            return frame.copy()

        t = animation.elapsed
        if stage == Stage.VANISHED:
            out = self.render_sky(t)
            self.draw_feathers(out, t)
            return out

        if stage == Stage.REASSEMBLE:
            # Reassemble directly into the current live camera feed.
            if t >= 6.05:
                return frame.copy()

            # Bring the crows back to wherever the person is now.
            if tracking.face is not None or np.any(tracking.mask > 0.5):
                self.begin(tracking)

            sky = self.render_sky(t)
            mask = self.refine_mask(frame, tracking)
            progress = 1.0 - ramp(t, 5.22, 5.92)
            dissolve, edge = self.dissolve_mask(progress)
            person = mask * dissolve
            room = ramp(t, 5.0, 5.6)
            visibility = room * (1.0 - mask) + person
            out = composite(frame, sky, visibility)

            behind = out.copy()
            self.draw_crows(behind, t, layer="back")
            out = composite(out, behind, person)

            if edge is not None:
                ink = np.empty_like(out)
                ink[:] = (20, 25, 150)
                out = composite(ink, out, edge * mask * 0.18)

            self.draw_feathers(out, t)
            self.draw_crows(frame=out, t=t, layer="front")
            if t >= 5.92:
                out = mix(out, frame, ramp(t, 5.92, 6.05))
            return out

        sky = self.render_sky(t)
        mask = self.refine_mask(frame, tracking)
        if stage == Stage.ACTIVATE:
            sky_amount = ramp(t, 0.0, 0.65)
            background = mix(frame, sky, sky_amount)
            alpha = mask
            eye_amount = ramp(t, 0.05, 0.40)

        elif stage == Stage.DISSOLVE:
            background = sky
            progress = ramp(t, 1.78, 2.62)
            dissolve, _ = self.dissolve_mask(progress)
            alpha = mask * dissolve
            eye_amount = 1.0

        else:
            return frame.copy()

        if stage == Stage.DISSOLVE:
            # The entire person becomes a black silhouette as the crows emerge.
            foreground = np.zeros_like(frame)
        else:
            # Keep the person's original skin tones and brightness.
            foreground = self.draw_eyes(frame, tracking.face, eye_amount, t, tracking.render_blink)

        # Distant birds and ink pass behind the person, creating depth.
        if 1.5 <= t < 2.8:
            background = background.copy()
            self.draw_crows(background, t, layer="back")

        out = composite(foreground, background, alpha)

        if stage == Stage.ACTIVATE and sky_amount > 0.001:
            rim = self.rim_light(alpha)
            out = cv2.add(out, cv2.convertScaleAbs(rim, alpha=sky_amount))

        self.draw_feathers(out, t)
        self.draw_crows(frame=out, t=t, layer="front")

        return out
