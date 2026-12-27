"""Procedural Tsukuyomi world: blood-red sky, dark clouds, and a monochrome landscape."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from sprites import make_genjutsu_moon, periodic_noise


LOCAL_BACKGROUND = Path(__file__).resolve().parent / "local_assets" / "tsukuyomi.png"


class TsukuyomiBackground:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.w = max(2, width // 2)
        self.h = max(2, height // 2)
        self.local_image = None
        self.moon = None
        if LOCAL_BACKGROUND.is_file():
            image = cv2.imread(str(LOCAL_BACKGROUND), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Could not read Tsukuyomi background: {LOCAL_BACKGROUND}")
            h, w = image.shape[:2]
            if w / h > width / height:
                crop = max(1, int(round(h * width / height)))
                left = (w - crop) // 2
                image = image[:, left:left + crop]
            elif w / h < width / height:
                crop = max(1, int(round(w * height / width)))
                top = (h - crop) // 2
                image = image[top:top + crop, :]
            self.local_image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            self._load_moon_layers()
        else:
            self._build()

    def _load_moon_layers(self) -> None:
        folder = LOCAL_BACKGROUND.parent
        metadata = folder / "tsukuyomi_layers.json"
        if not metadata.is_file():
            return
        info = json.loads(metadata.read_text())
        digest = hashlib.sha256(LOCAL_BACKGROUND.read_bytes()).hexdigest()
        if info.get("source_sha256") != digest:
            # A different user-supplied background is displayed as provided.
            return
        sky = cv2.imread(str(folder / "tsukuyomi_sky.png"), cv2.IMREAD_COLOR)
        moon = cv2.imread(str(folder / "tsukuyomi_moon.png"), cv2.IMREAD_UNCHANGED)
        if sky is None or moon is None or moon.ndim != 3 or moon.shape[2] != 4:
            raise RuntimeError("Could not read the separated Tsukuyomi sky and moon.")
        self.local_image = cv2.resize(sky, (self.width, self.height), interpolation=cv2.INTER_AREA)

        # Use the disappearing effect's moon at the same fixed position in the sky.
        size = max(2, int(round(self.width * 0.30)))
        self.moon = make_genjutsu_moon(size)
        cx, cy = self.width * 0.67, self.height * 0.36
        x0 = int(round(cx - size * 0.5))
        y0 = int(round(cy - size * 0.5))
        x1, y1 = x0 + size, y0 + size
        ax0, ay0 = max(0, x0), max(0, y0)
        ax1, ay1 = min(self.width, x1), min(self.height, y1)
        if ax1 > ax0 and ay1 > ay0:
            patch = self.moon[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]
            alpha = np.ascontiguousarray(patch[:, :, 3], dtype=np.float32) / 255.0
            color = np.ascontiguousarray(patch[:, :, :3])
            roi = self.local_image[ay0:ay1, ax0:ax1]
            roi[:] = cv2.blendLinear(color, roi, alpha, 1.0 - alpha)

    def _build(self) -> None:
        w, h = self.w, self.h
        rng = np.random.default_rng(29)
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        xn, yn = x / w, y / h
        aspect = w / h

        # Flat brick-red anime sky, darker at the top and near the horizon.
        horizon = 0.77
        stops = np.array([0.0, 0.28, 0.62, horizon, 1.0], np.float32)
        colors = np.array([
            [24, 22, 105],
            [35, 39, 151],
            [39, 48, 166],
            [25, 25, 119],
            [12, 10, 35],
        ], np.float32)
        base = np.empty((h, w, 3), np.float32)
        for c in range(3):
            base[:, :, c] = np.interp(yn, stops, colors[:, c])

        noise = periodic_noise(h, w, rng, scale=5)
        base += (noise[..., None] - 0.5) * np.array([8, 10, 22], np.float32)

        # Place the moon to the side so the person's head does not cover it.
        mx, my = 0.67, 0.36
        dx = (xn - mx) * aspect
        dy = yn - my
        dist = np.sqrt(dx * dx + dy * dy)
        radius = 0.15 * aspect

        halo = np.exp(-np.maximum(dist - radius, 0) / 0.065)
        dark = np.array([12, 10, 48], np.float32)
        base = base * (1 - 0.72 * halo[..., None]) + dark * (0.72 * halo[..., None])

        moon_alpha = np.clip((radius - dist) * h + 0.5, 0, 1)[..., None]
        sprite = make_genjutsu_moon(max(2, int(round(w * 0.30))))
        size = sprite.shape[0]
        map_x = ((dx / radius + 1) * size * 0.5 - 0.5).astype(np.float32)
        map_y = ((dy / radius + 1) * size * 0.5 - 0.5).astype(np.float32)
        moon = cv2.remap(
            sprite[:, :, :3], map_x, map_y, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ).astype(np.float32)
        base = base * (1 - moon_alpha) + moon * moon_alpha

        vignette = 1 - 0.30 * np.clip(
            ((xn - 0.5) / 0.7) ** 2 + ((yn - 0.45) / 0.8) ** 2, 0, 1
        )
        base *= vignette[..., None]
        self.base = np.clip(base, 0, 255).astype(np.uint8)

        self.clouds = []
        for layer, speed in enumerate((5.0, -10.0)):
            ss = 2
            alpha = np.zeros((h * ss, w * ss), np.uint8)
            count = 12 if layer == 0 else 9
            for i in range(count):
                cx = rng.uniform(0, 1)
                cy = rng.uniform(0.03, 0.74)
                length = rng.uniform(0.12, 0.34)
                thickness = rng.uniform(0.012, 0.035) * (1.0 if layer == 0 else 1.35)
                u = np.linspace(-1, 1, 80)
                envelope = np.maximum(1 - u * u, 0) ** 1.3
                phase = rng.uniform(0, 2 * math.pi)
                center = cy + 0.012 * np.sin(u * 3 + phase) - 0.025 * u
                upper = center - thickness * envelope * (
                    0.8 + 0.25 * np.sin(u * 9 + phase) + 0.15 * np.sin(u * 17)
                )
                lower = center + thickness * 0.65 * envelope
                for wrap in (-1, 0, 1):
                    px = (cx + wrap + u * length) * w * ss
                    points = np.column_stack([
                        np.concatenate([px, px[::-1]]),
                        np.concatenate([upper, lower[::-1]]) * h * ss,
                    ])
                    cv2.fillPoly(
                        alpha, [np.round(points).astype(np.int32)],
                        int(rng.integers(150, 205) if layer == 0 else rng.integers(215, 250)),
                        cv2.LINE_AA,
                    )
            alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA)
            alpha = cv2.GaussianBlur(alpha, (0, 0), 1.4 if layer == 0 else 0.65)
            alpha[int(h * horizon):, :] = 0
            self.clouds.append((np.concatenate([alpha, alpha], axis=1), speed))

        # Monochrome foreground gives the illusion its inverted, dreamlike look.
        land = np.zeros((h * 2, w * 2, 4), np.uint8)

        def point(px, py):
            return (int(round(px * w * 2)), int(round(py * h * 2)))

        def polygon(points, color):
            cv2.fillPoly(
                land, [np.array([point(*p) for p in points], np.int32)],
                (*color, 255), cv2.LINE_AA,
            )

        xs = np.linspace(0, 1, 100)
        ridge = (
            horizon - 0.025
            - 0.025 * np.sin(xs * 13 + 1)
            - 0.018 * np.sin(xs * 29 + 2)
            - 0.012 * np.sin(xs * 57)
        )
        polygon(
            [(0, horizon + 0.01)] + list(zip(xs, ridge)) + [(1, horizon + 0.01)],
            (38, 35, 48),
        )

        def branch(px, py, angle, length, thickness, depth):
            ex = px + math.cos(angle) * length / aspect
            ey = py + math.sin(angle) * length
            color = (17, 15, 20, 255)
            cv2.line(
                land, point(px, py), point(ex, ey), color,
                max(1, int(round(thickness * h * 2))), cv2.LINE_AA,
            )
            if depth <= 0:
                return
            branch(
                ex, ey, angle - rng.uniform(0.30, 0.65),
                length * rng.uniform(0.62, 0.76), thickness * 0.62, depth - 1,
            )
            branch(
                ex, ey, angle + rng.uniform(0.28, 0.62),
                length * rng.uniform(0.60, 0.75), thickness * 0.58, depth - 1,
            )
            if depth >= 4:
                branch(
                    ex, ey, angle + rng.uniform(-0.1, 0.1),
                    length * 0.65, thickness * 0.65, depth - 1,
                )

        for px, length, depth in (
            (0.055, 0.15, 6),
            (0.31, 0.065, 5),
            (0.73, 0.075, 5),
            (0.94, 0.16, 6),
        ):
            branch(px, horizon + 0.015, -math.pi / 2 + rng.uniform(-0.12, 0.12),
                   length, length * 0.16, depth)

        # Black water with broken horizontal reflections.
        hy = int(round(horizon * h * 2))
        for row in range(hy, h * 2):
            f = (row - hy) / max(1, h * 2 - hy)
            land[row, :, :3] = (
                int(24 - 13 * f),
                int(22 - 12 * f),
                int(35 - 20 * f),
            )
            land[row, :, 3] = 255
        cv2.line(land, point(0, horizon), point(1, horizon), (65, 57, 75, 255), 2, cv2.LINE_AA)

        for _ in range(150):
            f = rng.uniform(0.01, 1.0)
            py = horizon + f * (1 - horizon)
            reflected = rng.random() < 0.48
            if reflected:
                px = mx + rng.normal(0, 0.045 + 0.07 * f)
                color = (65, 62, 112, 255)
            else:
                px = rng.uniform(0, 1)
                gray = int(rng.integers(35, 85))
                color = (gray, gray, gray, 255)
            half = rng.uniform(0.008, 0.055) * (0.5 + f)
            cv2.line(
                land, point(px - half, py), point(px + half, py), color,
                max(1, int(round(1 + 2 * f))), cv2.LINE_AA,
            )

        # Jagged rocks frame the lower corners.
        polygon(
            [(0, 0.80), (0.035, 0.77), (0.07, 0.82), (0.10, 0.81),
             (0.15, 0.91), (0.22, 1), (0, 1)],
            (12, 11, 14),
        )
        polygon(
            [(0, 0.80), (0.035, 0.77), (0.07, 0.82), (0.10, 0.81),
             (0.15, 0.91), (0.10, 0.85), (0.065, 0.86), (0.035, 0.81)],
            (105, 102, 108),
        )
        polygon(
            [(1, 0.78), (0.965, 0.76), (0.93, 0.82), (0.89, 0.84),
             (0.85, 0.93), (0.79, 1), (1, 1)],
            (12, 11, 14),
        )
        polygon(
            [(1, 0.78), (0.965, 0.76), (0.93, 0.82), (0.89, 0.84),
             (0.85, 0.93), (0.91, 0.86), (0.94, 0.85), (0.965, 0.80)],
            (105, 102, 108),
        )

        land = cv2.resize(land, (w, h), interpolation=cv2.INTER_AREA)
        self.land = land[:, :, :3].copy()
        self.land_alpha = land[:, :, 3].astype(np.float32) / 255.0

    def render(self, t: float) -> np.ndarray:
        if self.local_image is not None:
            return self.local_image.copy()
        w, h = self.w, self.h
        out = self.base.copy()
        for tiled, speed in self.clouds:
            offset = (t * speed) % w
            matrix = np.array([[1, 0, -offset], [0, 1, 0]], np.float32)
            alpha = cv2.warpAffine(
                tiled, matrix, (w, h), flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            ).astype(np.float32) / 255.0
            cloud = np.empty_like(out)
            cloud[:] = (12, 10, 19)
            out = cv2.blendLinear(cloud, out, alpha, 1.0 - alpha)
        out = cv2.blendLinear(self.land, out, self.land_alpha, 1.0 - self.land_alpha)
        return cv2.resize(out, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
