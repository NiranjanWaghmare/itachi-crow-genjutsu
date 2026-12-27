"""Synthetic scene for trying the effects without a webcam."""

from __future__ import annotations

import math

import cv2
import numpy as np

from gestures import Tracking
from effects import EYES, composite


class DemoScene:
    def __init__(self, width: int = 1280, height: int = 720):
        self.width = width
        self.height = height
        self.room = self._room()

    def _room(self) -> np.ndarray:
        w, h = self.width, self.height
        y = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        top = np.array([150, 158, 164], np.float32)
        bottom = np.array([105, 116, 126], np.float32)
        img = np.broadcast_to(top * (1 - y) + bottom * y, (h, w, 3)).copy().astype(np.uint8)

        def rect(a, b, c, d, color, thickness=-1):
            cv2.rectangle(
                img,
                (int(a * w), int(b * h)),
                (int(c * w), int(d * h)),
                color,
                thickness,
                cv2.LINE_AA,
            )

        # Window, curtains, shelves, and a desk.
        rect(0.06, 0.10, 0.30, 0.65, (205, 211, 211))
        rect(0.075, 0.12, 0.285, 0.63, (174, 157, 112))
        rect(0.075, 0.40, 0.285, 0.63, (119, 139, 105))
        rect(0.176, 0.12, 0.184, 0.63, (211, 215, 213))
        rect(0.075, 0.365, 0.285, 0.38, (211, 215, 213))
        rect(0.045, 0.08, 0.075, 0.70, (75, 83, 112))
        rect(0.285, 0.08, 0.32, 0.70, (75, 83, 112))

        for level in (0.30, 0.53):
            rect(0.72, level, 0.95, level + 0.018, (62, 78, 99))
        colors = [(65, 70, 135), (110, 100, 65), (70, 115, 90), (130, 90, 80), (80, 80, 150)]
        for i, color in enumerate(colors):
            x = 0.735 + i * 0.025
            rect(x, 0.30 - (0.10 + 0.015 * (i % 3)), x + 0.019, 0.30, color)

        rect(0.84, 0.46, 0.90, 0.53, (65, 85, 145))
        for i in range(7):
            angle = -160 + i * 23
            cx = int((0.87 + 0.035 * math.cos(math.radians(angle))) * w)
            cy = int((0.43 + 0.055 * math.sin(math.radians(angle))) * h)
            cv2.ellipse(img, (cx, cy), (int(w * 0.012), int(h * 0.055)), angle + 90, 0, 360,
                        (55, 105, 65), -1, cv2.LINE_AA)

        rect(0, 0.82, 1, 1, (77, 91, 108))
        rect(0, 0.81, 1, 0.83, (100, 119, 139))
        rect(0.08, 0.76, 0.15, 0.81, (60, 65, 75))
        rect(0.78, 0.77, 0.91, 0.81, (145, 145, 150))
        return img

    def frame(self, t: float, empty: bool = False) -> tuple[np.ndarray, Tracking]:
        w, h = self.width, self.height
        if empty:
            return self.room.copy(), Tracking(
                np.zeros((h, w), np.float32), (int(w * .3), int(h * .15), int(w * .7), h)
            )

        # Draw at a fixed design resolution, then resize if needed.
        dw, dh = 1280, 720
        person = np.zeros((dh, dw, 3), np.uint8)
        mask = np.zeros((dh, dw), np.uint8)
        dx = int(round(12 * math.sin(t * 1.1)))
        dy = int(round(5 * math.sin(t * 1.7)))

        def shift(points):
            return np.asarray(points, np.int32) + np.array([dx, dy], np.int32)

        def poly(points, color):
            p = shift(points)
            cv2.fillPoly(person, [p], color, cv2.LINE_AA)
            cv2.fillPoly(mask, [p], 255, cv2.LINE_AA)

        def ellipse(center, axes, color, angle=0):
            c = (int(center[0] + dx), int(center[1] + dy))
            cv2.ellipse(person, c, axes, angle, 0, 360, color, -1, cv2.LINE_AA)
            cv2.ellipse(mask, c, axes, angle, 0, 360, 255, -1, cv2.LINE_AA)

        skin = (139, 174, 211)
        hair = (25, 23, 29)
        # Long hair, shoulders, cloak, and high collar.
        poly([(535, 250), (520, 420), (490, 535), (550, 565), (735, 565),
              (785, 525), (755, 250), (710, 155), (575, 155)], hair)
        poly([(565, 440), (455, 480), (390, 555), (350, 730), (930, 730),
              (885, 550), (815, 480), (710, 440)], (39, 35, 43))
        poly([(575, 390), (570, 475), (640, 520), (710, 475), (700, 390)], skin)
        poly([(548, 425), (590, 510), (640, 535), (690, 510), (730, 425),
              (755, 535), (640, 600), (520, 535)], (52, 43, 50))
        cv2.line(person, (640, 590 + dy), (640 + dx, 719), (80, 70, 80), 3, cv2.LINE_AA)
        for cx in (475, 805):
            cv2.circle(person, (cx + dx, 565 + dy), 25, (45, 45, 155), -1, cv2.LINE_AA)
            cv2.ellipse(person, (cx + dx, 565 + dy), (25, 25), 0, 0, 180,
                        (190, 190, 195), -1, cv2.LINE_AA)

        ellipse((640, 290), (112, 145), skin)
        # Hair framing the face.
        poly([(525, 300), (520, 215), (550, 155), (610, 125), (680, 130),
              (735, 165), (760, 230), (752, 365), (725, 250), (690, 205),
              (650, 245), (625, 200), (575, 250), (550, 365)], hair)
        # Forehead protector.
        poly([(532, 190), (746, 188), (748, 224), (530, 226)], (45, 43, 52))
        poly([(590, 188), (690, 187), (691, 226), (589, 228)], (145, 145, 150))
        cv2.circle(person, (640 + dx, 207 + dy), 10, (65, 65, 70), 2, cv2.LINE_AA)

        face = np.zeros((478, 2), np.float32)
        face[:] = (640 + dx, 300 + dy)

        def setp(i, x, y):
            face[i] = (x + dx, y + dy)

        setp(234, 528, 300)
        setp(454, 752, 300)
        setp(10, 640, 145)
        setp(152, 640, 435)

        for side, (iris, ids) in zip((-1, 1), EYES):
            ex, ey = 640 + side * 47, 278
            # Build an almond-shaped contour in the same order as the mesh.
            outer = ex + side * 30
            inner = ex - side * 30
            pts = []
            for j in range(8):
                u = j / 8
                pts.append((outer + (inner - outer) * u, ey - 13 * math.sin(math.pi * u)))
            for j in range(8):
                u = j / 8
                pts.append((inner + (outer - inner) * u, ey + 12 * math.sin(math.pi * u)))
            for idx, p in zip(ids, pts):
                setp(idx, *p)
            cv2.fillPoly(person, [shift(pts)], (225, 230, 232), cv2.LINE_AA)
            cv2.polylines(person, [shift(pts)], True, (35, 30, 35), 2, cv2.LINE_AA)
            cv2.circle(person, (ex + dx, ey + dy), 11, (45, 55, 65), -1, cv2.LINE_AA)
            cv2.circle(person, (ex + dx, ey + dy), 5, (15, 15, 18), -1, cv2.LINE_AA)
            setp(iris, ex, ey)
            for k, (ox, oy) in enumerate(((10, 0), (0, -10), (-10, 0), (0, 10)), 1):
                setp(iris + k, ex + ox, ey + oy)
            cv2.line(person, (ex - 30 + dx, ey - 25 + dy),
                     (ex + 30 + dx, ey - 25 - side * 5 + dy), hair, 5, cv2.LINE_AA)
            # Tear-like lines associated with the character.
            cv2.line(person, (ex + dx, ey + 17 + dy), (ex + side * 3 + dx, ey + 65 + dy),
                     (105, 130, 165), 2, cv2.LINE_AA)

        cv2.polylines(person, [shift([(640, 280), (632, 323), (646, 325)])], False,
                      (105, 135, 170), 2, cv2.LINE_AA)
        cv2.line(person, (615 + dx, 365 + dy), (665 + dx, 365 + dy), (75, 85, 125), 3, cv2.LINE_AA)
        for idx, x, y in [
            (61, 615, 365), (291, 665, 365), (13, 640, 362), (14, 640, 368),
            (0, 640, 357), (17, 640, 373), (78, 622, 365), (308, 658, 365),
            (82, 630, 361), (87, 630, 369), (312, 650, 361), (317, 650, 369),
        ]:
            setp(idx, x, y)

        alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (5, 5), 1.0)
        if (w, h) != (dw, dh):
            person = cv2.resize(person, (w, h), interpolation=cv2.INTER_LINEAR)
            alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)
            face *= np.array([w / dw, h / dh], np.float32)
        frame = composite(person, self.room, alpha)
        bbox = (
            int((350 + dx) * w / dw),
            int((125 + dy) * h / dh),
            int((930 + dx) * w / dw),
            h,
        )
        return frame, Tracking(alpha, bbox, face, [])
