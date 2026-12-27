"""Procedural artwork. All colors are BGR; sprites use straight-alpha BGRA."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


def bezier(p0, p1, p2, p3, n: int = 18) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
    p0, p1, p2, p3 = (np.asarray(p, dtype=np.float32) for p in (p0, p1, p2, p3))
    return (
        (1 - t) ** 3 * p0
        + 3 * (1 - t) ** 2 * t * p1
        + 3 * (1 - t) * t**2 * p2
        + t**3 * p3
    )


def periodic_noise(h: int, w: int, rng: np.random.Generator, scale: float = 4.0) -> np.ndarray:
    """Fractal noise that tiles seamlessly in both directions."""
    white = rng.standard_normal((h, w)).astype(np.float32)
    fy = np.fft.fftfreq(h)[:, None] * h
    fx = np.fft.rfftfreq(w)[None, :] * w
    freq = np.sqrt((fy * 1.0) ** 2 + (fx * 0.65) ** 2)
    spectrum = np.fft.rfft2(white)
    filt = 1.0 / (1.0 + (freq / scale) ** 2) ** 1.15
    filt[0, 0] = 0
    out = np.fft.irfft2(spectrum * filt, s=(h, w)).astype(np.float32)
    lo, hi = np.percentile(out, [1, 99])
    return np.clip((out - lo) / (hi - lo + 1e-6), 0, 1).astype(np.float32)


def _canvas_points(points: np.ndarray, size: int) -> np.ndarray:
    pts = (np.asarray(points, dtype=np.float32) * 0.5 + 0.5) * (size - 1)
    return np.round(pts * 16).astype(np.int32)


def _fill(img: np.ndarray, points, color) -> None:
    cv2.fillPoly(img, [_canvas_points(np.asarray(points), img.shape[0])], color, cv2.LINE_AA, shift=4)


def _line(img: np.ndarray, points, color, thickness: int = 1) -> None:
    cv2.polylines(
        img,
        [_canvas_points(np.asarray(points), img.shape[0])],
        False,
        color,
        thickness,
        cv2.LINE_AA,
        shift=4,
    )


def _ellipse(img, center, axes, angle, color) -> None:
    size = img.shape[0]
    c = tuple(int(round((v * 0.5 + 0.5) * (size - 1))) for v in center)
    a = tuple(max(1, int(round(v * 0.5 * size))) for v in axes)
    cv2.ellipse(img, c, a, angle, 0, 360, color, -1, cv2.LINE_AA)


def make_crow(phase: float, size: int = 192) -> np.ndarray:
    """Sharp black anime crow silhouette with long, swept wings."""
    ss = size * 2
    img = np.zeros((ss, ss, 4), np.uint8)
    black = (12, 9, 12, 255)

    p = 2.0 * math.pi * phase
    flap = math.cos(p)
    flex = math.sin(p)

    def wing(side):
        # A continuous silhouette: smooth leading edge and tapered flight
        # feathers along the trailing edge.
        leading = np.concatenate([
            bezier((0.00, -0.08), (0.15, -0.13), (0.27, -0.27), (0.40, -0.30)),
            bezier((0.40, -0.30), (0.60, -0.31), (0.79, -0.36), (0.98, -0.49)),
        ])
        trailing = np.array([
            (0.82, -0.29),
            (0.89, -0.29),
            (0.69, -0.16),
            (0.76, -0.16),
            (0.55, -0.05),
            (0.60, -0.04),
            (0.40, 0.05),
            (0.43, 0.07),
            (0.25, 0.12),
            (0.27, 0.14),
            (0.10, 0.17),
            (0.00, 0.15),
        ], dtype=np.float32)
        pts = np.concatenate([leading, trailing])

        x = pts[:, 0].copy()
        y = pts[:, 1].copy()

        # Raise and lower the entire wing, bending the outer wing slightly
        # later than the shoulder.
        angle = -0.40 * flap + 0.20
        outer = np.clip((x - 0.35) / 0.63, 0.0, 1.0)
        y += 0.13 * flex * outer ** 1.5
        # Narrow the wing slightly during the downstroke.
        y = y * (0.88 + 0.12 * abs(flap))

        c, s = math.cos(angle), math.sin(angle)
        xx = c * x - s * y
        yy = s * x + c * y

        # Slightly shorter left wing gives a three-quarter perspective.
        span = 0.73 if side < 0 else 0.76
        out = np.column_stack([
            side * (0.055 + xx * span),
            -0.01 + yy * 0.94,
        ])
        _fill(img, out.astype(np.float32), black)

    wing(-1)
    wing(1)

    # Narrow body, pointed head and beak, and a split fan tail.
    body = np.array([
        (-0.015, -0.40),
        (0.035, -0.46),
        (0.100, -0.45),
        (0.135, -0.39),
        (0.290, -0.335),
        (0.135, -0.305),
        (0.100, -0.20),
        (0.120, -0.02),
        (0.095, 0.14),
        (0.060, 0.29),
        (0.165, 0.55),
        (0.075, 0.50),
        (0.055, 0.59),
        (-0.005, 0.51),
        (-0.075, 0.56),
        (-0.080, 0.48),
        (-0.160, 0.50),
        (-0.065, 0.27),
        (-0.105, 0.10),
        (-0.110, -0.06),
        (-0.060, -0.25),
    ], dtype=np.float32)
    # Shorten the neck while keeping the head above the wings.
    upper = body[:, 1] < -0.20
    body[upper, 1] += 0.09 * np.clip((-0.20 - body[upper, 1]) / 0.16, 0, 1)
    _fill(img, body, black)

    out = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return _fix_transparent_colors(out, (12, 9, 12))


def make_crow_variant(phase: float, variant: int, size: int = 192) -> np.ndarray:
    """Four distinct anime crow designs, each with glowing red eyes."""
    ss = size * 2
    img = np.zeros((ss, ss, 4), np.uint8)
    flap = math.cos(2 * math.pi * phase)
    flex = math.sin(2 * math.pi * phase)
    red = (25, 25, 255, 255)

    def poly(points, color):
        _fill(img, np.asarray(points, dtype=np.float32), color)

    def line(points, color, width=0.012):
            _line(img, np.asarray(points, dtype=np.float32), color,
                  max(1, int(round(width * ss * 0.5))))

    def ellipse(center, axes, color, angle=0):
        _ellipse(img, center, axes, angle, color)

    def eye(x, y, radius=0.043):
        ellipse((x, y), (radius * 1.55, radius * 1.25), (15, 15, 115, 255))
        ellipse((x, y), (radius * 1.15, radius), red)
        ellipse((x + radius * 0.15, y), (radius * 0.32, radius * 0.65), (10, 5, 20, 255))

    if variant == 0:
        base = make_crow(phase, size)
        # Add a pair of red eyes to the classic crow.
        img = cv2.resize(base, (ss, ss), interpolation=cv2.INTER_LINEAR)
        eye(0.015, -0.325, 0.034)
        eye(0.105, -0.325, 0.034)
        out = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        return _fix_transparent_colors(out, (12, 9, 12))

    if variant == 1:
        # Side-profile crow flying forward, with a long horizontal body.
        dark = (22, 15, 20, 255)
        mid = (48, 30, 40, 255)
        light = (75, 43, 62, 255)

        def side_wing(offset, color, edge):
            lift = -0.62 * flap
            root = np.array([0.02 + offset, -0.04], np.float32)
            elbow = np.array([-0.20 + offset, -0.30 + lift * 0.45], np.float32)
            tip = np.array([-0.72 + offset, -0.40 + lift + 0.08 * flex], np.float32)
            pts = [
                root + (0.22, 0.02),
                elbow + (0.20, -0.08),
                elbow + (0.00, -0.12),
                tip + (0.25, -0.02),
                tip,
                tip + (0.30, 0.13),
                tip + (0.12, 0.20),
                tip + (0.40, 0.25),
                tip + (0.27, 0.34),
                elbow + (0.02, 0.30),
                root + (-0.30, 0.13),
            ]
            # Keep raised wings inside the sprite throughout the flap.
            def fit(point):
                p = np.asarray(point, dtype=np.float32).copy()
                if p[1] < -0.45:
                    p[1] = -0.45 + (p[1] + 0.45) * 0.65
                return p

            poly([fit(p) for p in pts], color)
            line([fit(p) for p in (root, elbow, tip)], edge, 0.018)

        side_wing(0.16, (32, 20, 29, 255), (55, 30, 45, 255))
        # Forked tail.
        poly([(-0.30, -0.02), (-0.94, -0.15), (-0.77, 0.04),
              (-0.96, 0.20), (-0.66, 0.17), (-0.76, 0.32),
              (-0.25, 0.18)], dark)
        ellipse((-0.02, 0.07), (0.43, 0.20), dark, -8)
        ellipse((0.37, -0.10), (0.19, 0.17), dark)
        # Thick, slightly hooked beak.
        poly([(0.49, -0.19), (0.72, -0.15), (0.91, -0.04),
              (0.72, -0.05), (0.50, 0.01)], (45, 40, 65, 255))
        line([(0.52, -0.075), (0.84, -0.05)], dark, 0.012)
        # Tucked feet.
        line([(-0.10, 0.23), (-0.20, 0.39), (-0.08, 0.40)], dark, 0.035)
        side_wing(-0.04, mid, light)
        line([(-0.30, 0.15), (0.05, 0.22), (0.30, 0.10)], light, 0.018)
        eye(0.42, -0.14, 0.052)

    elif variant == 2:
        # Broad raven facing the viewer, with separated finger-like feathers.
        dark = (35, 18, 25, 255)
        wing_color = (57, 27, 39, 255)
        edge = (90, 40, 65, 255)

        for side in (-1, 1):
            def tr(points):
                result = []
                for x, y in points:
                    yy = y - flap * 0.38 * x + flex * 0.06 * x * x
                    result.append((side * x, yy))
                return result

            poly(tr([(0.08, -0.12), (0.38, -0.35), (0.65, -0.32),
                     (0.72, 0.10), (0.38, 0.30), (0.08, 0.22)]), dark)
            # Individual broad primary feathers.
            for j in range(6):
                start = np.array([0.20 + j * 0.075, -0.08 + j * 0.005])
                angle = math.radians(-48 + j * 17)
                length = [0.60, 0.72, 0.70, 0.62, 0.52, 0.43][j]
                direction = np.array([math.cos(angle), math.sin(angle)])
                normal = np.array([-direction[1], direction[0]])
                tip = start + direction * length
                pts = [
                    start - normal * 0.09,
                    start + direction * length * 0.65 - normal * 0.10,
                    tip,
                    start + direction * length * 0.72 + normal * 0.09,
                    start + normal * 0.10,
                ]
                poly(tr(pts), wing_color if j % 2 == 0 else dark)
                line(tr([start, start + direction * length * 0.82]), edge, 0.012)
            poly(tr([(0.06, -0.15), (0.35, -0.38), (0.57, -0.30),
                     (0.43, -0.08), (0.12, 0.12)]), wing_color)

        # Wide fan-shaped tail.
        poly([(-0.13, 0.25), (-0.34, 0.72), (-0.18, 0.68),
              (-0.12, 0.82), (0.00, 0.73), (0.12, 0.82),
              (0.18, 0.68), (0.34, 0.72), (0.13, 0.25)], dark)
        ellipse((0, 0.08), (0.23, 0.36), dark)
        # Crested head.
        poly([(-0.17, -0.20), (-0.22, -0.43), (-0.10, -0.39),
              (-0.04, -0.53), (0.06, -0.41), (0.20, -0.46),
              (0.18, -0.19), (0.10, -0.08), (-0.10, -0.08)], dark)
        poly([(-0.075, -0.25), (0.075, -0.25), (0.00, -0.02)],
             (55, 48, 85, 255))
        eye(-0.105, -0.30, 0.043)
        eye(0.105, -0.30, 0.043)
        line([(-0.10, 0.05), (0, 0.15), (0.10, 0.05)], edge, 0.016)
        line([(-0.10, 0.18), (0, 0.28), (0.10, 0.18)], edge, 0.016)

    else:
        # Slim, swept-wing crow diving forward with a long pointed tail.
        dark = (28, 20, 18, 255)
        mid = (55, 43, 30, 255)
        edge = (100, 72, 48, 255)

        for side in (-1, 1):
            def tr(points):
                result = []
                for x, y in points:
                    yy = y + (0.25 - 0.30 * flap) * x
                    xx = x * (0.91 + 0.09 * flap)
                    result.append((side * xx, yy))
                return result

            leading = bezier((0.06, -0.25), (0.35, -0.48),
                             (0.62, -0.30), (0.94, 0.12))
            trailing = np.array([
                (0.65, 0.06), (0.76, 0.27), (0.49, 0.17),
                (0.57, 0.38), (0.32, 0.25), (0.34, 0.43),
                (0.08, 0.20),
            ], dtype=np.float32)
            poly(tr(np.concatenate([leading, trailing])), mid)
            line(tr(leading), edge, 0.022)
            line(tr([(0.12, -0.08), (0.43, -0.10), (0.76, 0.10)]), dark, 0.035)

        poly([(-0.10, 0.22), (-0.20, 0.65), (0.00, 0.94),
              (0.20, 0.65), (0.10, 0.22)], dark)
        line([(0, 0.30), (0, 0.78)], edge, 0.015)
        poly([(0, -0.57), (0.13, -0.43), (0.15, -0.15),
              (0.11, 0.25), (0, 0.43), (-0.11, 0.25),
              (-0.15, -0.15), (-0.13, -0.43)], dark)
        poly([(-0.07, -0.49), (0, -0.82), (0.07, -0.49)],
             (65, 55, 65, 255))
        eye(-0.075, -0.40, 0.038)
        eye(0.075, -0.40, 0.038)

    out = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return _fix_transparent_colors(out, (12, 9, 12))


def _fix_transparent_colors(img: np.ndarray, color) -> np.ndarray:
    """Avoid dark/bright fringes by restoring straight color at partial alpha.

    Drawing antialiased shapes onto a zeroed canvas produces premultiplied-like
    edge pixels. Convert those edges back to straight alpha.
    """
    out = img.copy()
    alpha = out[:, :, 3].astype(np.float32)
    partial = (alpha > 0) & (alpha < 255)
    if np.any(partial):
        rgb = out[:, :, :3].astype(np.float32)
        rgb[partial] = np.clip(rgb[partial] * (255.0 / alpha[partial, None]), 0, 255)
        out[:, :, :3] = rgb.astype(np.uint8)
    out[alpha == 0, :3] = color
    return out


def make_feather(variant: int = 0, size: int = 128) -> np.ndarray:
    ss = size * 2
    img = np.zeros((ss, ss, 4), dtype=np.uint8)
    rng = np.random.default_rng(100 + variant)
    bend = (-0.12, 0.08, 0.16, -0.04)[variant % 4]
    width = (0.25, 0.21, 0.28, 0.23)[variant % 4]

    t = np.linspace(0, 1, 90, dtype=np.float32)
    # t=0 is the upper tip; t=1 is the base of the quill.
    cy = -0.88 + 1.76 * t
    cx = bend * np.sin(np.pi * t) - 0.04 * (t - 0.5)
    vane_t = np.clip(t / 0.82, 0, 1)
    profile = np.maximum(np.sin(np.pi * vane_t), 0) ** 0.72
    profile *= 0.75 + 0.35 * vane_t
    serration = 1.0 - 0.10 * (0.5 + 0.5 * np.sin(t * 115 + variant)) ** 3
    for notch in rng.uniform(0.25, 0.72, 2):
        serration *= 1.0 - 0.38 * np.exp(-((t - notch) / 0.018) ** 2)

    left = cx - width * 0.78 * profile * serration
    right = cx + width * profile * (1.0 - 0.06 * np.sin(t * 90 + 1.0) ** 2)
    n = int(np.searchsorted(t, 0.82))
    left_pts = np.stack([left[:n], cy[:n]], axis=1)
    right_pts = np.stack([right[:n], cy[:n]], axis=1)
    polygon = np.concatenate([left_pts, right_pts[::-1]], axis=0)
    _fill(img, polygon, (15, 11, 14, 255))
    right_poly = np.concatenate([np.stack([cx[:n], cy[:n]], axis=1), right_pts[::-1]])
    _fill(img, right_poly, (29, 21, 27, 255))

    for k in np.linspace(0.10, 0.78, 19):
        i = int(k * (len(t) - 1))
        j = max(0, i - 7)
        _line(img, [(cx[i], cy[i]), (left[j] * 0.92 + cx[j] * 0.08, cy[j])], (43, 32, 40, 255), 1)
        _line(img, [(cx[i], cy[i]), (right[j] * 0.92 + cx[j] * 0.08, cy[j])], (52, 38, 47, 255), 1)

    _line(img, np.stack([cx, cy], axis=1), (65, 49, 57, 255), 3)
    out = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return _fix_transparent_colors(out, (15, 11, 14))


def make_sharingan(size: int = 128) -> np.ndarray:
    ss = size * 3
    y, x = np.mgrid[0:ss, 0:ss].astype(np.float32)
    x = (x + 0.5 - ss / 2) / (ss / 2)
    y = (y + 0.5 - ss / 2) / (ss / 2)
    r = np.sqrt(x * x + y * y)
    theta = np.arctan2(y, x)

    img = np.zeros((ss, ss, 4), dtype=np.uint8)

    # Deep crimson iris with fine radial fibers and a dark outer limbus.
    fibers = (
        0.50 * np.sin(theta * 43 + 2.0 * np.sin(theta * 7) + r * 5)
        + 0.30 * np.sin(theta * 71 - r * 9 + np.sin(theta * 11))
        + 0.20 * np.sin(theta * 23 + r * 13)
    )
    collarette = np.exp(-((r - 0.40) / 0.13) ** 2)
    limbus = np.clip((r - 0.72) / 0.26, 0, 1)
    limbus = limbus * limbus * (3 - 2 * limbus)
    shade = 0.78 + 0.10 * fibers + 0.18 * collarette
    shade *= 1.0 - 0.62 * limbus

    base = np.array([36, 40, 207], dtype=np.float32)
    color = base * shade[..., None]
    img[:, :, :3] = np.clip(color, 0, 255).astype(np.uint8)
    img[:, :, 3] = (np.clip((0.98 - r) / 0.16, 0, 1) * 255).astype(np.uint8)

    ink = (16, 14, 29, 255)
    center = (ss // 2, ss // 2)
    cv2.circle(img, center, int(ss * 0.5 * 0.88), (19, 17, 48, 255),
               max(2, int(ss * 0.018)), cv2.LINE_AA)
    cv2.circle(img, center, int(ss * 0.5 * 0.57), (20, 16, 48, 255),
               max(1, int(ss * 0.008)), cv2.LINE_AA)

    for k in range(3):
        a = -math.pi / 2 + k * 2 * math.pi / 3
        # A tomoe: round head with a tapering curved tail.
        u = np.linspace(0, 1, 30, dtype=np.float32)
        ang = a - 0.95 * u
        rad = 0.57 - 0.04 * u
        cx = rad * np.cos(ang)
        cy = rad * np.sin(ang)
        w = 0.125 * (1 - u) ** 1.25
        outer = np.stack([(rad + w) * np.cos(ang), (rad + w) * np.sin(ang)], axis=1)
        inner = np.stack([(rad - w) * np.cos(ang), (rad - w) * np.sin(ang)], axis=1)
        _fill(img, np.concatenate([outer, inner[::-1]]), ink)
        _ellipse(img, (float(cx[0]), float(cy[0])), (0.125, 0.125), 0, ink)

    # Distinct black pupil with a softly blended edge.
    pupil = np.clip((0.32 - r) / 0.055, 0, 1)[..., None]
    pupil_color = np.array([9, 8, 10], dtype=np.float32)
    img[:, :, :3] = np.rint(
        img[:, :, :3].astype(np.float32) * (1 - pupil) + pupil_color * pupil
    ).astype(np.uint8)

    out = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    # Preserve the feathered outer alpha while avoiding undefined transparent RGB.
    out[out[:, :, 3] == 0, :3] = (20, 20, 100)
    return out


def make_mangekyo(size: int = 128) -> np.ndarray:
    """Itachi-style three-bladed Mangekyo with the same realistic iris colors."""
    base = make_sharingan(size)
    ss = size * 3
    y, x = np.mgrid[0:ss, 0:ss].astype(np.float32)
    x = (x + 0.5 - ss / 2) / (ss / 2)
    y = (y + 0.5 - ss / 2) / (ss / 2)
    r = np.sqrt(x * x + y * y)
    theta = np.arctan2(y, x)

    fibers = (
        0.50 * np.sin(theta * 43 + 2.0 * np.sin(theta * 7) + r * 5)
        + 0.30 * np.sin(theta * 71 - r * 9 + np.sin(theta * 11))
        + 0.20 * np.sin(theta * 23 + r * 13)
    )
    limbus = np.clip((r - 0.72) / 0.26, 0, 1)
    limbus = limbus * limbus * (3 - 2 * limbus)
    shade = (0.78 + 0.10 * fibers + 0.18 * np.exp(-((r - 0.40) / 0.13) ** 2))
    shade *= 1.0 - 0.62 * limbus

    img = np.zeros((ss, ss, 4), np.uint8)
    img[:, :, :3] = np.clip(
        np.array([36, 40, 207], np.float32) * shade[..., None], 0, 255
    ).astype(np.uint8)
    img[:, :, 3] = (np.clip((0.98 - r) / 0.16, 0, 1) * 255).astype(np.uint8)
    ink = (16, 14, 29, 255)
    center = (ss // 2, ss // 2)
    cv2.circle(img, center, int(ss * 0.5 * 0.88), (19, 17, 48, 255),
               max(2, int(ss * 0.018)), cv2.LINE_AA)

    # Three curved blades sweep outward from the central pupil.
    u = np.linspace(0.0, 1.0, 40, dtype=np.float32)
    for k in range(3):
        start = -math.pi / 2 + k * 2 * math.pi / 3
        radius = 0.12 + 0.70 * u
        angle = start + 1.05 * u ** 1.25
        width = 1.05 * np.maximum(np.sin(np.pi * np.clip(u, 0, 1)), 0) ** 0.75
        width *= 1.0 - 0.35 * u
        leading = angle - width * 0.30
        trailing = angle - width
        a = np.column_stack([radius * np.cos(leading), radius * np.sin(leading)])
        b = np.column_stack([radius * np.cos(trailing), radius * np.sin(trailing)])
        _fill(img, np.concatenate([a, b[::-1]]), ink)

    pupil = np.clip((0.29 - r) / 0.055, 0, 1)[..., None]
    img[:, :, :3] = np.rint(
        img[:, :, :3].astype(np.float32) * (1 - pupil)
        + np.array([9, 8, 10], np.float32) * pupil
    ).astype(np.uint8)
    out = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    out[:, :, 3] = base[:, :, 3]
    out[out[:, :, 3] == 0, :3] = (20, 20, 100)
    return out


def make_rinnegan(size: int = 256) -> np.ndarray:
    """Sasuke-style lavender Rinnegan with concentric rings and six tomoe."""
    ss = size * 2
    y, x = np.mgrid[0:ss, 0:ss].astype(np.float32)
    x = (x + 0.5 - ss / 2) / (ss / 2)
    y = (y + 0.5 - ss / 2) / (ss / 2)
    r = np.sqrt(x * x + y * y)

    inner = np.array([222, 190, 211], dtype=np.float32)
    outer = np.array([190, 145, 177], dtype=np.float32)
    shade = np.clip(r, 0, 1)[..., None]
    color = inner * (1 - shade) + outer * shade

    img = np.zeros((ss, ss, 4), np.uint8)
    img[:, :, :3] = np.clip(color, 0, 255).astype(np.uint8)
    img[:, :, 3] = (np.clip((1.0 - r) / 0.015, 0, 1) * 255).astype(np.uint8)

    center = (ss // 2, ss // 2)
    for radius in (0.20, 0.39, 0.59, 0.79, 0.97):
        cv2.circle(
            img, center, int(round(radius * ss * 0.5)),
            (105, 57, 91, 255), max(2, int(round(ss * 0.012))), cv2.LINE_AA,
        )

    ink = (35, 20, 32, 255)
    u = np.linspace(0.0, 1.0, 30, dtype=np.float32)
    for ring, offset, head in ((0.30, -math.pi / 2, 0.052), (0.59, math.pi / 6, 0.058)):
        for k in range(3):
            a = offset + k * 2 * math.pi / 3
            ang = a - 0.48 * u
            width = head * (1 - u) ** 1.2
            outer_pts = np.column_stack([
                (ring + width) * np.cos(ang),
                (ring + width) * np.sin(ang),
            ])
            inner_pts = np.column_stack([
                (ring - width) * np.cos(ang),
                (ring - width) * np.sin(ang),
            ])
            _fill(img, np.concatenate([outer_pts, inner_pts[::-1]]), ink)
            _ellipse(
                img, (float(ring * math.cos(a)), float(ring * math.sin(a))),
                (head, head), 0, ink,
            )

    pupil = np.clip((0.085 - r) / 0.018, 0, 1)[..., None]
    img[:, :, :3] = np.rint(
        img[:, :, :3].astype(np.float32) * (1 - pupil)
        + np.array([20, 12, 18], np.float32) * pupil
    ).astype(np.uint8)
    out = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    out[out[:, :, 3] == 0, :3] = (190, 145, 177)

    # Keep the rings and tomoe readable within a narrow eye opening,
    # while extending the purple color across the rest of the eye.
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = (size - 1) * 0.5
    scale = 0.62
    compact = cv2.remap(
        out,
        (xx - c) / scale + c,
        (yy - c) / scale + c,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(190, 145, 177, 0),
    )
    radius = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / (size * 0.5)
    a = compact[:, :, 3:4].astype(np.float32) / 255.0
    extension = np.empty_like(out[:, :, :3])
    extension[:] = (190, 145, 177)
    for ring in (0.76, 0.91):
        line = np.exp(-0.5 * ((radius - ring) / 0.008) ** 2)[..., None]
        extension = np.rint(
            extension * (1 - line) + np.array([105, 57, 91], np.float32) * line
        ).astype(np.uint8)
    compact[:, :, :3] = np.rint(
        compact[:, :, :3].astype(np.float32) * a + extension.astype(np.float32) * (1 - a)
    ).astype(np.uint8)
    compact[:, :, 3] = out[:, :, 3]
    return compact


@dataclass
class SkyLayers:
    base: np.ndarray
    clouds_far: np.ndarray
    clouds_near: np.ndarray
    far_alpha: np.ndarray
    near_alpha: np.ndarray


def make_sky(width: int, height: int, seed: int = 7) -> SkyLayers:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    xn = x / width
    yn = y / height
    aspect = width / height

    top = np.array([18, 5, 55], dtype=np.float32)
    mid = np.array([18, 18, 155], dtype=np.float32)
    bottom = np.array([12, 8, 75], dtype=np.float32)
    t1 = np.clip(yn / 0.62, 0, 1)[..., None]
    t2 = np.clip((yn - 0.62) / 0.38, 0, 1)[..., None]
    base = top * (1 - t1) + mid * t1
    base = base * (1 - t2) + bottom * t2

    sx, sy = 0.67, 0.36
    dx = (xn - sx) * aspect
    dy = yn - sy
    dist = np.sqrt(dx * dx + dy * dy)
    radius = 0.205
    angle = np.arctan2(dy, dx)

    halo = np.exp(-np.maximum(dist - radius, 0) / 0.16)
    wide = np.exp(-dist / 0.65)
    base += halo[..., None] * np.array([8, 40, 105], dtype=np.float32)
    base += wide[..., None] * np.array([0, 12, 35], dtype=np.float32)

    rays = (0.5 + 0.5 * np.sin(angle * 18 + 1.7 * np.sin(angle * 5))) ** 6
    rays *= np.exp(-dist / 0.55) * np.clip((dist - radius) / 0.08, 0, 1)
    base += rays[..., None] * np.array([3, 15, 30], dtype=np.float32)

    sun_alpha = np.clip((radius - dist) * height + 0.5, 0, 1)
    texture = periodic_noise(height, width, rng, scale=9)
    sun_t = np.clip((yn - (sy - radius)) / (2 * radius), 0, 1)
    sun_top = np.array([35, 125, 255], dtype=np.float32)
    sun_bottom = np.array([12, 38, 235], dtype=np.float32)
    sun = sun_top * (1 - sun_t[..., None]) + sun_bottom * sun_t[..., None]
    sun += (texture[..., None] - 0.5) * 22
    # Concentric rings turn the sun into an ominous genjutsu moon.
    for fraction, strength in ((0.48, 0.16), (0.72, 0.22), (0.91, 0.30)):
        band = np.exp(-((dist - radius * fraction) / 0.0035) ** 2)
        sun *= 1.0 - strength * band[..., None]
    base = base * (1 - sun_alpha[..., None]) + sun * sun_alpha[..., None]

    # Broken concentric rings around the sun.
    for fraction, thickness, strength in ((1.12, 0.0028, 1.0), (1.30, 0.0018, 0.55), (1.65, 0.0022, 0.35)):
        ring = np.exp(-((dist - radius * fraction) / thickness) ** 2)
        segments = np.clip(0.65 + 0.8 * np.sin(angle * 3 + fraction * 8), 0, 1)
        base += (ring * segments * strength)[..., None] * np.array([12, 38, 85], dtype=np.float32)

    vignette = 1.0 - 0.38 * np.clip(((xn - 0.5) / 0.75) ** 2 + ((yn - 0.48) / 0.8) ** 2, 0, 1)
    base *= vignette[..., None]

    # Distant silhouetted mountain ridges anchor the scene.
    for layer, (level, amp, color) in enumerate(
        [
            (0.79, 0.055, (13, 5, 40)),
            (0.88, 0.045, (9, 3, 23)),
        ]
    ):
        xs = np.linspace(0, 1, width, dtype=np.float32)
        ridge = np.full(width, level, dtype=np.float32)
        for k in range(1, 9):
            ridge += amp / k**0.8 * np.sin(2 * np.pi * (k * xs * 1.3) + rng.uniform(0, 6.28))
        m = np.clip((yn - ridge[None, :]) * height + 0.5, 0, 1)[..., None]
        base = base * (1 - m) + np.array(color, dtype=np.float32) * m

    base = np.clip(base, 0, 255).astype(np.uint8)

    def clouds(scale: float, threshold: float, opacity: float, color, bands):
        n = periodic_noise(height, width, rng, scale=scale)
        detail = periodic_noise(height, width, rng, scale=scale * 3.5)
        n = 0.78 * n + 0.22 * detail
        band = np.zeros((height, 1), dtype=np.float32)
        yy = np.linspace(0, 1, height, dtype=np.float32)[:, None]
        for center, spread, strength in bands:
            band += strength * np.exp(-0.5 * ((yy - center) / spread) ** 2)
        a = np.clip((n - threshold + 0.20 * (band - 0.5)) / 0.055, 0, 1)
        a = a * a * (3 - 2 * a)
        a *= np.clip(band, 0, 1) * opacity
        # Dark red upper edges give the clouds a lit, cel-shaded rim.
        shifted = np.roll(a, 3, axis=0)
        rim = np.clip(a - shifted, 0, 1)
        c = np.empty((height, width, 3), dtype=np.float32)
        c[:] = color
        c += (detail[..., None] - 0.5) * 8
        c += rim[..., None] * np.array([10, 18, 100], dtype=np.float32)
        return np.clip(c, 0, 255).astype(np.uint8), a.astype(np.float32)

    far, far_a = clouds(
        3.0, 0.55, 0.72, (22, 10, 55),
        [(0.12, 0.16, 0.9), (0.48, 0.10, 0.65), (0.70, 0.15, 0.8)],
    )
    near, near_a = clouds(
        2.5, 0.60, 0.92, (10, 5, 20),
        [(0.02, 0.15, 1.0), (0.53, 0.08, 0.75), (0.91, 0.16, 1.0)],
    )
    return SkyLayers(base, far, near, far_a, near_a)


def make_genjutsu_moon(size: int = 384) -> np.ndarray:
    """Extract the fixed moon used by the disappearing effect."""
    height = max(2, int(round(size / 0.410)))
    width = max(2, int(round(height * 16 / 9)))
    sky = make_sky(width, height).base

    # Sample the moon disc directly so its colors, texture, and rings match.
    coords = (np.arange(size, dtype=np.float32) + 0.5) / size * 2.0 - 1.0
    u, v = np.meshgrid(coords, coords)
    radius = 0.205 * height
    map_x = (0.67 * width + u * radius).astype(np.float32)
    map_y = (0.36 * height + v * radius).astype(np.float32)
    color = cv2.remap(
        sky, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    dist = np.sqrt(u * u + v * v)
    alpha = np.clip((1.0 - dist) * size * 0.5, 0.0, 1.0)
    return np.dstack([color, np.rint(alpha * 255).astype(np.uint8)])


@dataclass
class Sprites:
    crows: list[np.ndarray]
    feathers: list[np.ndarray]
    sharingan: np.ndarray
    mangekyo: np.ndarray
    crow_variants: list[list[np.ndarray]]


def generate_sprites(flap_frames: int = 16) -> Sprites:
    variants = [
        [make_crow_variant(i / flap_frames, variant) for i in range(flap_frames)]
        for variant in range(4)
    ]
    return Sprites(
        crows=variants[0],
        crow_variants=variants,
        feathers=[make_feather(i) for i in range(4)],
        sharingan=make_sharingan(),
        mangekyo=make_mangekyo(),
    )


if __name__ == "__main__":
    from pathlib import Path

    target = Path(__file__).resolve().parent / "assets"
    target.mkdir(exist_ok=True)
    sprites = generate_sprites()
    sheet = np.full((3 * 192, 4 * 192, 3), (35, 30, 150), dtype=np.uint8)
    for i, sprite in enumerate(sprites.crows):
        row, col = divmod(i, 4)
        a = sprite[:, :, 3:4].astype(np.float32) / 255
        tile = sheet[row * 192 : (row + 1) * 192, col * 192 : (col + 1) * 192]
        tile[:] = (sprite[:, :, :3] * a + tile * (1 - a)).astype(np.uint8)
    cv2.imwrite(str(target / "crow_preview.png"), sheet)
    print(f"Wrote {target / 'crow_preview.png'}")
