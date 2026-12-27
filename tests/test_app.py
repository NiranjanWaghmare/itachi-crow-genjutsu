import contextlib
import io
import unittest

import cv2
import numpy as np

from demo import DemoScene
from effects import Animation, EffectRenderer, Stage
from gestures import GestureDetector, MaskStabilizer, jutsu_pose
from main import Controller, draw_preview, fit_frame


def hand_at(face, offset=(0, 0)):
    mouth = (face[13] + face[14]) / 2 + np.asarray(offset, dtype=np.float32)
    hand = np.zeros((21, 2), dtype=np.float32)
    hand[:] = mouth + (0, 150)
    hand[0] = mouth + (0, 180)
    hand[5] = mouth + (-15, 90)
    hand[6] = mouth + (-10, 55)
    hand[7] = mouth + (-5, 28)
    hand[8] = mouth
    hand[9] = mouth + (5, 90)
    hand[10] = mouth + (10, 55)
    hand[11] = mouth + (15, 28)
    hand[12] = mouth + (18, 0)
    return hand


def raised_seal(center=(850, 450)):
    hand = np.zeros((21, 2), np.float32)
    hand[0] = (0, 0)
    hand[1:5] = [(-25, -20), (-45, -40), (-35, -65), (-10, -70)]
    for mcp, x in ((5, -25), (9, -5), (13, 15), (17, 35)):
        hand[mcp] = (x, -75)
        if mcp in (5, 9):
            hand[mcp + 1] = (x, -115)
            hand[mcp + 2] = (x, -145)
            hand[mcp + 3] = (x, -170)
        else:
            hand[mcp + 1] = (x, -100)
            hand[mcp + 2] = (x, -80)
            hand[mcp + 3] = (x, -60)
    return hand + np.asarray(center, dtype=np.float32)


class AppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = DemoScene()
        cls.renderer = EffectRenderer()

    def setUp(self):
        self.frame, self.tracking = self.scene.frame(0)
        self.controller = Controller(self.renderer)
        self.stdout = contextlib.redirect_stdout(io.StringIO())
        self.stdout.__enter__()

    def test_timeline(self):
        a = Animation()
        a.start(10)
        for elapsed, stage in [
            (0, Stage.ACTIVATE),
            (1.49, Stage.ACTIVATE),
            (1.5, Stage.DISSOLVE),
            (2.8, Stage.VANISHED),
            (4.99, Stage.VANISHED),
            (5.0, Stage.REASSEMBLE),
            (6.04, Stage.REASSEMBLE),
            (6.05, Stage.IDLE),
        ]:
            a.update(10 + elapsed)
            self.assertEqual(a.stage, stage)

    def test_loop(self):
        a = Animation(loop=True)
        a.start(0)
        self.assertEqual(a.update(6.05), "finished")
        self.assertFalse(a.active)
        self.assertIsNone(a.update(9.49))
        self.assertEqual(a.update(9.5), "restarted")
        self.assertEqual(a.stage, Stage.ACTIVATE)

    def test_private_overlay(self):
        c = self.controller
        out = c.process(self.frame, self.tracking, 1.0)
        np.testing.assert_array_equal(out, self.frame)
        preview = draw_preview(
            out, self.tracking, c.animation, c.gesture, 1.0, 30, True, "test"
        )
        self.assertFalse(np.array_equal(preview, out))
        np.testing.assert_array_equal(out, self.frame)
        hidden = draw_preview(
            out, self.tracking, c.animation, c.gesture, 1.0, 30, False, "test"
        )
        np.testing.assert_array_equal(hidden, out)
        self.assertTrue(c.trigger(self.tracking, 1.0))

    def test_space_and_hud(self):
        c = self.controller
        c.key(ord(" "), self.tracking, 6)
        self.assertEqual(c.animation.stage, Stage.ACTIVATE)
        c.key(ord(" "), self.tracking, 6.5)
        self.assertEqual(c.animation.stage, Stage.IDLE)
        c.key(ord("l"), self.tracking, 7)
        self.assertTrue(c.animation.loop)
        c.key(ord("h"), self.tracking, 7.3)
        self.assertFalse(c.show_hud)

    def test_gesture_hold_and_release(self):
        face = self.tracking.face
        self.assertTrue(jutsu_pose(face, [hand_at(face)]))
        self.assertFalse(jutsu_pose(face, [hand_at(face, (300, 0))]))
        self.assertFalse(jutsu_pose(None, [hand_at(face)]))

        g = GestureDetector()
        self.assertFalse(g.update(True, 0))
        self.assertFalse(g.update(True, 0.2))
        self.assertTrue(g.update(True, 0.35))
        self.assertFalse(g.update(True, 2.0))
        self.assertFalse(g.update(False, 2.1))
        self.assertFalse(g.update(False, 2.3))
        self.assertFalse(g.update(True, 2.4))
        self.assertTrue(g.update(True, 2.76))

    def test_raised_shinobi_seal_triggers_crows(self):
        from dataclasses import replace
        from gestures import shinobi_seal

        face = self.tracking.face
        seal = raised_seal()
        self.assertTrue(shinobi_seal(face, [seal]))

        mirrored = seal.copy()
        mirrored[:, 0] = 1280 - mirrored[:, 0]
        self.assertTrue(shinobi_seal(face, [mirrored]))

        upside_down = 2 * seal[0] - seal
        self.assertFalse(shinobi_seal(face, [upside_down]))

        open_hand = seal.copy()
        for mcp in (13, 17):
            for j in range(1, 4):
                open_hand[mcp + j] = seal[mcp] + (0, -30 * j)
        self.assertFalse(shinobi_seal(face, [open_hand]))

        peace = seal.copy()
        peace[8, 0] -= 45
        peace[12, 0] += 45
        self.assertFalse(shinobi_seal(face, [peace]))

        lowered = raised_seal((850, 1100))
        self.assertFalse(shinobi_seal(face, [lowered]))

        tracking = replace(self.tracking, hands=[seal])
        c = self.controller
        c.process(self.frame, tracking, 1.0)
        c.process(self.frame, tracking, 1.2)
        self.assertEqual(c.animation.stage, Stage.IDLE)
        c.process(self.frame, tracking, 1.36)
        self.assertEqual(c.animation.stage, Stage.ACTIVATE)

    def test_person_turns_black_when_crows_start(self):
        r = self.renderer
        r.begin(self.tracking)
        a = Animation()
        a.start(0)

        a.set_time(1.4)
        before = r.render(self.frame, self.tracking, a)
        self.assertGreater(int(before[330, 640].max()), 50)

        # Hide the birds to inspect the silhouette itself.
        from unittest.mock import patch
        with patch.object(r, "draw_crows"), patch.object(r, "draw_feathers"):
            for elapsed in (1.5, 1.7, 2.0):
                a.set_time(elapsed)
                out = r.render(self.frame, self.tracking, a)
                if elapsed < 1.78:
                    np.testing.assert_array_equal(out[250:650, 590:690], 0)
                else:
                    self.assertLess(float(out[250:650, 590:690].mean()), 80)

        a.set_time(6.05)
        np.testing.assert_array_equal(r.render(self.frame, self.tracking, a), self.frame)

    def test_render_stages(self):
        r = self.renderer
        r.begin(self.tracking)
        a = Animation()
        a.start(0)

        a.set_time(0)
        np.testing.assert_array_equal(r.render(self.frame, self.tracking, a), self.frame)

        # The vanished output must be independent of the live foreground.
        for t in (2.8, 3.5, 4.99):
            a.set_time(t)
            out1 = r.render(self.frame, self.tracking, a)
            out2 = r.render(np.zeros_like(self.frame), self.tracking, a)
            np.testing.assert_array_equal(out1, out2)
            expected = r.render_sky(t)
            r.draw_feathers(expected, t)
            np.testing.assert_array_equal(out1, expected)
            self.assertEqual(out1.dtype, np.uint8)

        a.set_time(6.05)
        np.testing.assert_array_equal(r.render(self.frame, self.tracking, a), self.frame)

    def test_eyes_follow_iris_and_stay_inside_eyelids(self):
        from effects import EYES

        face = self.tracking.face.copy()
        frame = self.frame.copy()
        out = self.renderer.draw_eyes(frame, face, 1.0, 0.5)
        changed = np.any(out != frame, axis=2)
        self.assertTrue(np.any(changed))

        allowed = np.zeros(frame.shape[:2], np.uint8)
        for iris, contour in EYES:
            eye = np.zeros_like(allowed)
            cv2.fillPoly(eye, [np.round(face[list(contour)]).astype(np.int32)], 1)
            iris_area = np.zeros_like(allowed)
            center = tuple(np.round(face[iris]).astype(int))
            radius = int(np.ceil(np.max(np.linalg.norm(face[iris + 1:iris + 5] - face[iris], axis=1)))) + 1
            cv2.circle(iris_area, center, radius, 1, -1)
            allowed |= eye & iris_area
        self.assertFalse(np.any(changed & (allowed == 0)))

        # Closing the eyes removes the overlay entirely.
        closed = face.copy()
        for iris, contour in EYES:
            closed[list(contour), 1] = face[iris, 1]
        np.testing.assert_array_equal(
            self.renderer.draw_eyes(frame, closed, 1.0, 0.5), frame
        )

    def test_partial_blink_clips_each_eye_to_its_eyelids(self):
        from effects import EYES

        face = self.tracking.face.copy()
        iris, ids = EYES[0]
        contour = face[list(ids)].copy()
        for k in range(1, 8):
            j = 16 - k
            middle = (contour[k] + contour[j]) * 0.5
            face[ids[k]] = contour[k] * 0.25 + middle * 0.75
            face[ids[j]] = contour[j] * 0.25 + middle * 0.75

        # Close the other eye completely.
        other, other_ids = EYES[1]
        for idx in other_ids:
            face[idx, 1] = face[other, 1]

        for mangekyo in (False, True):
            with self.subTest(mangekyo=mangekyo):
                self.renderer.mangekyo = mangekyo
                out = self.renderer.draw_eyes(self.frame, face, 1.0, 0.0)
                changed = np.any(out != self.frame, axis=2)
                allowed = np.zeros(self.frame.shape[:2], np.uint8)
                cv2.fillPoly(
                    allowed, [np.round(face[list(ids)]).astype(np.int32)], 1
                )
                allowed = cv2.dilate(allowed, np.ones((3, 3), np.uint8))
                self.assertTrue(np.any(changed[:, :640]))
                self.assertFalse(np.any(changed & (allowed == 0)))
                self.assertFalse(np.any(changed[:, 640:]))

                full = self.renderer.draw_eyes(self.frame, self.tracking.face, 1.0, 0.0)
                x, y = np.round(face[iris]).astype(int)
                # The remaining visible iris keeps its color instead of fading out.
                region = (slice(y - 1, y + 2), slice(x - 7, x + 8))
                visible_change = np.abs(
                    out[region].astype(int) - self.frame[region].astype(int)
                ).max()
                full_change = np.abs(
                    full[region].astype(int) - self.frame[region].astype(int)
                ).max()
                self.assertGreater(int(visible_change), int(full_change) * 0.5)

        nearly_closed = self.tracking.face.copy()
        for iris, ids in EYES:
            contour = self.tracking.face[list(ids)]
            middle_y = float(self.tracking.face[iris, 1])
            nearly_closed[list(ids), 1] = (
                middle_y + (contour[:, 1] - middle_y) * 0.22
            )
        closed = self.renderer.draw_eyes(
            self.frame, nearly_closed, 1.0, 0.0, (0.95, 0.95)
        )
        np.testing.assert_array_equal(closed, self.frame)

    def test_closed_eyes_hide_all_eye_effects(self):
        from gestures import BlinkDetector, EyeVisibility

        face = self.tracking.face.copy()
        frame = self.frame.copy()

        def scaled(amount):
            from effects import EYES
            result = face.copy()
            for _, ids in EYES:
                contour = face[list(ids)]
                middle = (contour[0] + contour[8]) * 0.5
                for idx in ids:
                    result[idx, 1] = middle[1] + (face[idx, 1] - middle[1]) * amount
            return result

        visibility = EyeVisibility()
        self.assertEqual(visibility.update(face, (0.1, 0.1)), (0.1, 0.1))
        partial = scaled(0.65)
        partial_scores = visibility.update(partial, (0.3, 0.3))
        residual = scaled(0.38)
        self.assertGreater(min(BlinkDetector.openness(residual)), 0.12)
        residual_scores = visibility.update(residual, (0.35, 0.35))
        self.assertEqual(residual_scores, (1.0, 1.0))
        self.assertEqual(visibility.update(face, (0.1, 0.1)), (0.1, 0.1))

        for mode in ("sharingan", "mangekyo", "rinnegan"):
            with self.subTest(mode=mode):
                self.renderer.mangekyo = mode != "sharingan"
                self.renderer.rinnegan = mode == "rinnegan"
                out = self.renderer.draw_eyes(frame, partial, 1.0, 0.0, partial_scores)
                self.assertTrue(np.any(out[:, :640] != frame[:, :640]))
                self.assertTrue(np.any(out[:, 640:] != frame[:, 640:]))

                for closed_face, scores in (
                    (face, (0.55, 0.55)),
                    (residual, residual_scores),
                    (scaled(0.12), None),
                ):
                    np.testing.assert_array_equal(
                        self.renderer.draw_eyes(frame, closed_face, 1.0, 0.0, scores),
                        frame,
                    )

                # Subject's right eye appears on the left side of the image.
                wink = self.renderer.draw_eyes(frame, face, 1.0, 0.0, (0.1, 0.8))
                np.testing.assert_array_equal(wink[:, :640], frame[:, :640])
                self.assertTrue(np.any(wink[:, 640:] != frame[:, 640:]))
                wink = self.renderer.draw_eyes(frame, face, 1.0, 0.0, (0.8, 0.1))
                np.testing.assert_array_equal(wink[:, 640:], frame[:, 640:])
                self.assertTrue(np.any(wink[:, :640] != frame[:, :640]))

    def test_eyelids_cover_each_iris_without_shrinking_it(self):
        from dataclasses import replace
        from unittest.mock import patch
        from effects import EYES

        c = Controller(self.renderer, eyes_only=True)
        face = self.tracking.face.copy()

        def counts(out):
            changed = np.any(out != self.frame, axis=2)
            result = []
            for iris, _ in EYES:
                x, y = np.round(face[iris]).astype(int)
                ys, xs = np.nonzero(changed[y - 30:y + 30, x - 35:x + 35])
                result.append((int(np.ptp(xs)) + 1 if len(xs) else 0,
                               int(np.ptp(ys)) + 1 if len(ys) else 0))
            return result

        def render(tracking, now):
            matrices = []
            original = cv2.warpAffine

            def capture(src, matrix, *args, **kwargs):
                if src is self.renderer.iris:
                    matrices.append(np.linalg.norm(matrix[:, :2], axis=0))
                return original(src, matrix, *args, **kwargs)

            with patch("effects.cv2.warpAffine", side_effect=capture):
                out = c.process(self.frame, tracking, now)
            return out, matrices

        self.renderer._open_iris.clear()
        initial, full_sizes = render(self.tracking, 1.0)
        full = counts(initial)
        self.assertEqual(len(full_sizes), 2)
        for eye_index in (0, 1):
            partial = face.copy()
            _, ids = EYES[eye_index]
            contour = face[list(ids)]
            for k in range(1, 8):
                j = 16 - k
                middle = (contour[k] + contour[j]) * 0.5
                partial[ids[k]] = contour[k] * 0.55 + middle * 0.45
                partial[ids[j]] = contour[j] * 0.55 + middle * 0.45

            tracking = replace(self.tracking, face=partial)
            out, sizes = render(tracking, 1.1 + eye_index * 0.1)
            size = counts(out)
            other = 1 - eye_index
            self.assertEqual(len(sizes), 2)
            np.testing.assert_allclose(sizes, full_sizes, rtol=0.001)
            self.assertGreater(size[eye_index][1], 0)
            self.assertLess(size[eye_index][1], full[eye_index][1])
            self.assertEqual(size[other], full[other])

    def test_tsukuyomi_uses_fixed_disappearing_effect_moon(self):
        from dataclasses import replace
        from sprites import make_sky

        first = self.renderer.apply_tsukuyomi(self.frame, self.tracking, 1.0, 0.0)
        bg = self.renderer.tsukuyomi
        if bg.moon is None:
            self.skipTest("Local Tsukuyomi moon layers are unavailable.")

        h, w = self.frame.shape[:2]
        cx, cy = int(w * 0.67), int(h * 0.36)
        sky = cv2.resize(make_sky(w, h).base, (w, h))
        center = (slice(cy - 40, cy + 40), slice(cx - 40, cx + 40))
        np.testing.assert_allclose(
            bg.render(0.0)[center].mean(axis=(0, 1)),
            sky[center].mean(axis=(0, 1)),
            atol=8,
        )
        self.assertEqual(bg.moon.shape[:2], (int(w * 0.30), int(w * 0.30)))

        # The background moon remains fixed even when the person moves.
        shift = np.array([-500, 0], np.float32)
        moved = replace(
            self.tracking,
            face=self.tracking.face + shift,
            mask=np.roll(self.tracking.mask, -500, axis=1),
        )
        second = self.renderer.apply_tsukuyomi(self.frame, moved, 1.0, 1.0)
        third = self.renderer.apply_tsukuyomi(
            self.frame, replace(moved, face=None), 1.0, 1.1
        )
        region = (slice(cy - 20, cy + 20), slice(cx + 100, cx + 160))
        np.testing.assert_array_equal(first[region], bg.render(0.0)[region])
        np.testing.assert_array_equal(first[region], second[region])
        np.testing.assert_array_equal(second[region], third[region])

    def test_camera_selection(self):
        from main import parse_args

        self.assertEqual(parse_args([]).camera, "dji")
        self.assertEqual(parse_args(["--camera", "dji"]).camera, "dji")
        self.assertEqual(parse_args(["--camera", "auto"]).camera, "auto")
        self.assertEqual(parse_args(["--camera", "iphone"]).camera, "iphone")
        self.assertEqual(parse_args(["--camera", "0"]).camera, 0)
        self.assertEqual(parse_args(["--camera", "2"]).camera, 2)

    def test_hands_keep_natural_color(self):
        from gestures import Tracking

        # A thin hand with uncertain segmentation.
        skin = np.array([90, 120, 155], np.uint8)
        frame = np.empty_like(self.frame)
        frame[:] = skin
        mask = np.zeros(frame.shape[:2], np.float32)
        mask[250:450, 600:612] = 0.65

        tracking = Tracking(mask=mask, bbox=(550, 200, 700, 500))
        refined = self.renderer.refine_mask(frame, tracking)
        self.assertGreater(float(refined[350, 606]), 0.98)

        animation = Animation()
        animation.start(0)
        animation.set_time(1.0)
        palm_mask = mask.copy()
        palm_mask[300:400, 580:632] = 0.65
        palm_tracking = Tracking(mask=palm_mask, bbox=tracking.bbox)
        out = self.renderer.render(frame, palm_tracking, animation)
        self.assertLessEqual(
            int(np.max(np.abs(out[350, 606].astype(int) - skin.astype(int)))), 3
        )

        # Hand landmarks restore areas missed by person segmentation.
        hand = hand_at(self.tracking.face)
        tracking = Tracking(
            mask=np.zeros_like(mask), bbox=(550, 200, 700, 500), hands=[hand]
        )
        refined = self.renderer.refine_mask(frame, tracking)
        x, y = np.round(hand[8]).astype(int)
        self.assertGreater(float(refined[y, x]), 0.95)

    def test_sprite_compositing(self):
        r = self.renderer
        dst = np.full((720, 1280, 3), 200, np.uint8)
        sprite = np.zeros((20, 20, 4), np.uint8)
        sprite[:] = (0, 0, 100, 128)
        r.draw_sprite(dst, sprite, 100, 100, 20)
        # Half-transparent red over gray.
        self.assertTrue(np.all(np.abs(dst[100, 100].astype(int) - [100, 100, 200]) <= 3))
        np.testing.assert_array_equal(dst[0, 0], [200, 200, 200])
        r.draw_sprite(dst, sprite, -5, -5, 20)
        r.draw_sprite(dst, sprite, 2000, 2000, 20)

    def test_mask_and_resize(self):
        m = MaskStabilizer(1280, 720)
        raw = np.zeros((270, 480), np.float32)
        raw[50:250, 150:330] = 1
        mask, bbox = m.update(raw, 1 / 30)
        self.assertEqual(mask.shape, (720, 1280))
        self.assertGreater(mask[300, 640], 0.99)
        self.assertLess(mask[0, 0], 0.01)
        self.assertTrue(np.any((mask > 0.05) & (mask < 0.95)))
        self.assertEqual(fit_frame(np.zeros((480, 640, 3), np.uint8)).shape, (720, 1280, 3))


    def test_return_goes_directly_to_current_live_feed(self):
        from gestures import Tracking

        c = self.controller
        self.assertTrue(c.trigger(self.tracking, 6.0))

        # The person returns at a different position in the current live frame.
        shift = 180
        moved = np.roll(self.frame, shift, axis=1)
        x0, y0, x1, y1 = self.tracking.bbox
        tracking = Tracking(
            mask=np.roll(self.tracking.mask, shift, axis=1),
            bbox=(x0 + shift, y0, x1 + shift, y1),
            face=self.tracking.face + np.array([shift, 0], dtype=np.float32),
        )
        start = c.process(moved, tracking, 11.0)
        expected = self.renderer.render_sky(5.0)
        self.renderer.draw_feathers(expected, 5.0)
        self.renderer.draw_crows(expected, 5.0, layer="back")
        self.renderer.draw_crows(expected, 5.0, layer="front")
        np.testing.assert_array_equal(start, expected)
        self.assertEqual(self.renderer.bbox, tuple(float(v) for v in tracking.bbox))

        for t in (5.2, 5.5, 5.8, 6.0):
            out = c.process(moved, tracking, 6.0 + t)
            self.assertEqual(out.shape, moved.shape)

        for t in (6.05, 6.5, 7.5, 9.5, 15.0):
            live = moved.copy()
            live[0, 0] = (int(t * 10) % 255, 80, 120)
            out = c.process(live, tracking, 6.0 + t)
            np.testing.assert_array_equal(out, live)
            self.assertEqual(c.animation.stage, Stage.IDLE)


    def test_eyes_only_mode(self):
        from dataclasses import replace
        from main import parse_args

        c = self.controller
        c.key(ord("l"), self.tracking, 0)
        c.trigger(self.tracking, 0.1)
        c.key(ord("e"), self.tracking, 0.5)
        self.assertTrue(c.eyes_only)
        self.assertFalse(c.animation.active)
        self.assertFalse(c.animation.loop)

        original = self.frame.copy()
        tracking = replace(self.tracking, hands=[hand_at(self.tracking.face)])
        for now in (1.0, 1.5, 10.0, 20.0):
            out = c.process(self.frame, tracking, now)
            expected = self.renderer.draw_eyes(self.frame, tracking.face, 1.0, now)
            np.testing.assert_array_equal(out, expected)
            self.assertFalse(np.array_equal(out, self.frame))
            np.testing.assert_array_equal(out[650:], self.frame[650:])
            self.assertEqual(c.animation.stage, Stage.IDLE)
        np.testing.assert_array_equal(self.frame, original)

        no_face = replace(self.tracking, face=None)
        np.testing.assert_array_equal(c.process(self.frame, no_face, 21), self.frame)

        c.key(ord("E"), self.tracking, 22)
        self.assertFalse(c.eyes_only)
        np.testing.assert_array_equal(c.process(self.frame, self.tracking, 22.1), self.frame)

        self.assertTrue(parse_args(["--eyes-only"]).eyes_only)
        c = Controller(self.renderer, eyes_only=True)
        c.key(ord(" "), self.tracking, 23)
        self.assertFalse(c.eyes_only)
        c.key(ord(" "), self.tracking, 24)
        self.assertEqual(c.animation.stage, Stage.ACTIVATE)


    def test_long_blink_activates_mangekyo_with_sound(self):
        from dataclasses import replace
        from unittest.mock import Mock

        c = self.controller
        c.sound = Mock()
        closed = replace(self.tracking, blink=(0.9, 0.9))
        opened = replace(self.tracking, blink=(0.1, 0.1))

        # A normal short blink does nothing.
        c.process(self.frame, closed, 0.0)
        c.process(self.frame, closed, 0.2)
        c.process(self.frame, opened, 0.25)
        self.assertFalse(c.mangekyo)

        # Closing only one eye does nothing.
        wink = replace(self.tracking, blink=(0.9, 0.1))
        for now in (0.4, 0.7, 1.0):
            c.process(self.frame, wink, now)
        self.assertFalse(c.mangekyo)

        for now in (1.2, 1.4, 1.6):
            c.process(self.frame, closed, now)
        self.assertFalse(c.mangekyo)
        c.process(self.frame, closed, 1.7)
        self.assertTrue(c.mangekyo)
        self.assertTrue(self.renderer.mangekyo)
        c.sound.play.assert_not_called()

        out = c.process(self.frame, opened, 1.8)
        c.sound.play.assert_called_once()
        self.renderer.mangekyo = False
        regular = self.renderer.draw_eyes(self.frame, opened.face, 1.0, 1.8)
        self.renderer.mangekyo = True
        self.assertFalse(np.array_equal(out, regular))
        out = c.process(self.frame, opened, 2.0)
        out = c.process(self.frame, opened, 2.16)
        background = self.renderer.tsukuyomi.render(2.16 - 1.8)
        np.testing.assert_array_equal(out[0, 0], background[0, 0])
        np.testing.assert_array_equal(out[650, 640], self.frame[650, 640])
        c.sound.play.assert_called_once()

        # A second long blink evolves the eye into Sasuke's Rinnegan.
        for now in (2.2, 2.5, 2.7):
            c.process(self.frame, closed, now)
        self.assertTrue(c.mangekyo)
        self.assertTrue(c.rinnegan)
        self.assertTrue(c.tsukuyomi_enabled)
        c.sound.play.assert_called_once()

        c.process(self.frame, opened, 2.8)
        self.assertEqual(c.sound.play.call_count, 2)
        out = c.process(self.frame, opened, 3.2)
        self.assertTrue(self.renderer.rinnegan)

        # Both eyes become purple.
        left = out[270:287, 679:696].astype(int)
        right = out[270:287, 585:602].astype(int)
        for eye in (left, right):
            self.assertGreater(float(eye[:, :, 0].mean()), float(eye[:, :, 1].mean()))
            self.assertGreater(float(eye[:, :, 0].mean()), float(eye[:, :, 2].mean()))

        # A third long blink turns the effect off.
        for now in (3.3, 3.6, 3.8):
            c.process(self.frame, closed, now)
        self.assertFalse(c.mangekyo)
        self.assertFalse(c.rinnegan)
        self.assertFalse(self.renderer.rinnegan)
        out = c.process(self.frame, opened, 3.9)
        self.assertFalse(np.array_equal(out[0, 0], self.frame[0, 0]))
        out = c.process(self.frame, opened, 4.2)
        np.testing.assert_array_equal(out, self.frame)
        self.assertEqual(c.sound.play.call_count, 2)

    def test_tsukuyomi_preserves_person_and_restores_previous_mode(self):
        from dataclasses import replace

        closed = replace(self.tracking, blink=(0.9, 0.9))
        opened = replace(self.tracking, blink=(0.1, 0.1))

        for key in (ord(" "), ord("e"), None):
            with self.subTest(key=key):
                c = Controller(self.renderer, eyes_only=key is None)
                c.process(self.frame, closed, 0.0)
                c.process(self.frame, closed, 0.3)
                c.process(self.frame, closed, 0.5)
                self.assertTrue(c.mangekyo)
                self.assertFalse(c.tsukuyomi_enabled)
                c.process(self.frame, opened, 0.6)
                self.assertTrue(c.tsukuyomi_enabled)

                moved = np.roll(self.frame, 180, axis=1)
                x0, y0, x1, y1 = self.tracking.bbox
                tracking = replace(
                    opened,
                    mask=np.roll(self.tracking.mask, 180, axis=1),
                    bbox=(x0 + 180, y0, x1 + 180, y1),
                    face=self.tracking.face + np.array([180, 0], np.float32),
                )
                original = moved.copy()
                out = c.process(moved, tracking, 1.0)
                self.assertFalse(np.array_equal(out[0, 0], moved[0, 0]))
                np.testing.assert_array_equal(out[650, 820], moved[650, 820])
                np.testing.assert_array_equal(out[300, 820], moved[300, 820])
                np.testing.assert_array_equal(moved, original)

                if key is None:
                    for now in (1.1, 1.4, 1.6):
                        c.process(moved, replace(tracking, blink=(0.9, 0.9)), now)
                    self.assertTrue(c.rinnegan)
                    c.process(moved, tracking, 1.7)
                    for now in (1.8, 2.1, 2.3):
                        c.process(moved, replace(tracking, blink=(0.9, 0.9)), now)
                else:
                    c.key(key, tracking, 1.1)
                self.assertFalse(c.mangekyo)
                out = c.process(moved, tracking, 2.7)
                if key is None:
                    expected = self.renderer.draw_eyes(moved, tracking.face, 1.0, 2.7)
                    np.testing.assert_array_equal(out, expected)
                else:
                    np.testing.assert_array_equal(out, moved)

    def test_blink_detection_from_landmarks_and_face_loss(self):
        from dataclasses import replace
        from effects import EYES
        from gestures import BlinkDetector

        detector = BlinkDetector()
        face = self.tracking.face.copy()
        for _, ids in EYES:
            contour = face[list(ids)]
            middle = (contour[0, 1] + contour[8, 1]) / 2
            face[list(ids), 1] = middle
        closed = replace(self.tracking, face=face, blink=None)
        missing = replace(self.tracking, face=None, blink=None)

        self.assertIsNone(detector.update(closed, 0.0))
        self.assertIsNone(detector.update(missing, 0.3))
        self.assertIsNone(detector.update(closed, 0.4))
        self.assertIsNone(detector.update(closed, 0.7))
        self.assertEqual(detector.update(closed, 0.9), "closed")
        self.assertIsNone(detector.update(closed, 1.1))
        self.assertEqual(detector.update(replace(self.tracking, blink=None), 1.2), "opened")

    def test_crow_sounds_follow_disappearance_and_return(self):
        from unittest.mock import Mock
        from sound import SoundPlayer, CROW_DISAPPEAR_SOUND, CROW_RETURN_SOUND
        import wave

        c = self.controller
        c.sound = Mock()
        c.trigger(self.tracking, 0.0)
        c.process(self.frame, self.tracking, 1.0)
        c.sound.play_crows.assert_not_called()

        c.process(self.frame, self.tracking, 1.5)
        c.sound.play_crows.assert_not_called()
        c.process(self.frame, self.tracking, 1.6)
        c.process(self.frame, self.tracking, 2.0)
        c.sound.play_crows.assert_called_once_with()

        # Stop immediately when the crows leave the screen.
        c.process(self.frame, self.tracking, 2.8)
        c.sound.stop_crows.assert_called_once()
        c.process(self.frame, self.tracking, 3.5)
        self.assertEqual(c.sound.play_crows.call_count, 1)

        c.process(self.frame, self.tracking, 5.1)
        c.process(self.frame, self.tracking, 5.5)
        self.assertEqual(c.sound.play_crows.call_count, 2)
        c.sound.play_crows.assert_called_with(returning=True)

        c.process(self.frame, self.tracking, 6.0)
        self.assertEqual(c.sound.stop_crows.call_count, 2)
        c.process(self.frame, self.tracking, 6.05)

        c.trigger(self.tracking, 7.0)
        c.process(self.frame, self.tracking, 8.6)
        c.key(ord(" "), self.tracking, 8.7)
        self.assertEqual(c.sound.stop_crows.call_count, 3)

        for path in (CROW_DISAPPEAR_SOUND, CROW_RETURN_SOUND):
            with wave.open(str(path)) as wav:
                self.assertGreater(wav.getnframes(), 0)
                self.assertLessEqual(wav.getnframes() / wav.getframerate(), 1.0)
                self.assertEqual(wav.getnchannels(), 2)

        player = SoundPlayer(custom=CROW_DISAPPEAR_SOUND, muted=True, enable_crows=True)
        try:
            player.play_crows()
            self.assertIsNone(player.crows.process)
        finally:
            player.close()

    def test_activation_sound_file(self):
        import tempfile
        import wave
        from pathlib import Path
        from unittest.mock import patch
        from sound import SoundPlayer

        with tempfile.TemporaryDirectory() as directory:
            local = Path(directory) / "custom.wav"
            with patch("sound.LOCAL_SOUND", local):
                player = SoundPlayer(muted=True)
                path = player.path
                try:
                    with wave.open(str(path), "rb") as wav:
                        self.assertEqual(wav.getnchannels(), 2)
                        self.assertGreater(wav.getnframes(), 0)
                    player.play()
                    self.assertIsNone(player.process)
                    local.write_bytes(path.read_bytes())
                finally:
                    player.close()
                self.assertFalse(path.exists())

                player = SoundPlayer(muted=True)
                try:
                    self.assertEqual(player.path, local.resolve())
                finally:
                    player.close()
                self.assertTrue(local.exists())

    def tearDown(self):
        self.renderer.mangekyo = False
        self.renderer.rinnegan = False
        self.stdout.__exit__(None, None, None)


if __name__ == "__main__":
    unittest.main()
