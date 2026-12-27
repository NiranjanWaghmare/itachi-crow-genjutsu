#!/usr/bin/env python3
"""Itachi Crow Genjutsu — real-time virtual webcam."""

from __future__ import annotations

import argparse
import math
import os
import platform
import select
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np

from cameras import CameraDevice, list_cameras
from effects import EFFECT_DURATION, LOOP_DURATION, Animation, EffectRenderer, Stage, mix, ramp
from gestures import BlinkDetector, GestureDetector, Tracking, jutsu_pose, shinobi_seal
from sound import SoundPlayer

WIDTH, HEIGHT = 1280, 720
WINDOW = "Itachi Crow Genjutsu"


def fit_frame(frame: np.ndarray, width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
    """Center-crop to the output aspect ratio and resize."""
    h, w = frame.shape[:2]
    if (w, h) == (width, height):
        return frame
    target = width / height
    if w / h > target:
        new_w = int(round(h * target))
        x = (w - new_w) // 2
        frame = frame[:, x : x + new_w]
    elif w / h < target:
        new_h = int(round(w / target))
        y = (h - new_h) // 2
        frame = frame[y : y + new_h, :]
    interpolation = cv2.INTER_AREA if frame.shape[1] > width else cv2.INTER_LINEAR
    return cv2.resize(frame, (width, height), interpolation=interpolation)


class CameraStream:
    """Keep only the newest webcam frame to minimize latency."""

    def __init__(self, index: int, fps: int):
        backend = cv2.CAP_AVFOUNDATION if platform.system() == "Darwin" else cv2.CAP_ANY
        self.index = index
        self.name = f"Camera {index}"
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError(
                f"Could not open camera {index}. Allow camera access in "
                "System Settings > Privacy & Security > Camera, or try --camera 1."
            )
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.condition = threading.Condition()
        self.frame: np.ndarray | None = None
        self.sequence = 0
        self.consumed = 0
        self.stopped = False
        self.error: str | None = None
        self.thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        failures = 0
        while True:
            with self.condition:
                if self.stopped:
                    break
            ok, frame = self.cap.read()
            with self.condition:
                if ok and frame is not None:
                    self.frame = frame
                    self.sequence += 1
                    failures = 0
                    self.condition.notify_all()
                else:
                    failures += 1
                    if failures >= 30:
                        self.error = "The webcam stopped delivering frames."
                        self.condition.notify_all()
                        break
            if not ok:
                time.sleep(0.03)

    def read(self) -> np.ndarray:
        timeout = 10.0 if self.frame is None else 5.0
        deadline = time.perf_counter() + timeout
        with self.condition:
            while self.sequence == self.consumed and not self.stopped:
                if self.error:
                    raise RuntimeError(self.error)
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    raise RuntimeError("Timed out waiting for a webcam frame.")
                self.condition.wait(remaining)
            if self.frame is None:
                raise RuntimeError("The webcam is closed.")
            self.consumed = self.sequence
            return self.frame.copy()

    def close(self) -> None:
        with self.condition:
            self.stopped = True
            self.condition.notify_all()
        self.thread.join(timeout=1.0)
        self.cap.release()


IPHONE_HELP = (
    "iPhone camera not found. Turn on Wi-Fi and Bluetooth on both devices, "
    "use the same Apple Account, and enable Settings > General > AirPlay & Continuity "
    "> Continuity Camera on your iPhone. Lock the iPhone and place it nearby, "
    "or connect it with a USB cable."
)


def camera_argument(value: str) -> int | str:
    if value.lower() in ("auto", "dji", "iphone"):
        return value.lower()
    try:
        index = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("Use a camera index, 'iphone', or 'auto'.") from None
    if index < 0:
        raise argparse.ArgumentTypeError("Camera index must be zero or greater.")
    return index


def available_cameras() -> list[CameraDevice]:
    try:
        return list_cameras()
    except (OSError, AttributeError, ValueError) as exc:
        print(f"Could not list camera names: {exc}", file=sys.stderr)
        return []


def open_camera(device: CameraDevice | int, fps: int) -> CameraStream:
    index = device.index if isinstance(device, CameraDevice) else device
    stream = CameraStream(index, fps)
    if isinstance(device, CameraDevice):
        stream.name = device.name
    print(f"Using camera {index}: {stream.name}")
    return stream


class TerminalKeys:
    """Allow keyboard controls from the launching terminal, even without preview."""

    def __init__(self):
        self.saved = None
        self.fd = None

    def open(self) -> None:
        if os.name != "posix" or not sys.stdin.isatty():
            return
        import termios
        import tty

        try:
            self.fd = sys.stdin.fileno()
            self.saved = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
        except (termios.error, OSError, ValueError):
            self.saved = None

    def poll(self) -> list[int]:
        if self.saved is None or self.fd is None:
            return []
        keys = []
        try:
            while select.select([self.fd], [], [], 0)[0]:
                data = os.read(self.fd, 32)
                if not data:
                    break
                keys.extend(data)
        except OSError:
            pass
        return keys

    def close(self) -> None:
        if self.saved is not None and self.fd is not None:
            import termios

            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)
            self.saved = None


def draw_preview(
    output: np.ndarray,
    tracking: Tracking,
    animation: Animation,
    gesture: GestureDetector,
    now: float,
    fps: float,
    show_hud: bool,
    status: str,
    notice: str = "",
    eyes_only: bool = False,
    mangekyo: bool = False,
    rinnegan: bool = False,
) -> np.ndarray:
    """Create a separate local image; never modify the virtual-camera frame."""
    preview = output.copy()
    if not show_hud:
        return preview

    overlay = preview.copy()
    cv2.rectangle(overlay, (0, 0), (WIDTH, 76), (15, 12, 18), -1)
    cv2.rectangle(overlay, (0, HEIGHT - 42), (WIDTH, HEIGHT), (15, 12, 18), -1)
    preview = cv2.addWeighted(overlay, 0.68, preview, 0.32, 0)

    timeline = f"{animation.elapsed:0.1f}/{EFFECT_DURATION:0.1f}s" if animation.active else ""
    loop = "ON" if animation.loop else "OFF"
    state = "SHARINGAN EYES" if eyes_only else animation.stage.value
    if mangekyo:
        state = "MANGEKYO SHARINGAN | TSUKUYOMI"
    if rinnegan:
        state = "RINNEGAN | TSUKUYOMI"
    line1 = f"{state}  {timeline}    {fps:0.0f} FPS    LOOP {loop}"
    line2 = status
    cv2.putText(preview, line1, (18, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(preview, line2, (18, 59), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (205, 205, 215), 1, cv2.LINE_AA)
    controls = "SPACE trigger/reset   E eyes only   B blink   M mute   H hide HUD   P hide preview   L loop   G gestures   C camera   Q quit"
    cv2.putText(preview, controls, (18, HEIGHT - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                (235, 235, 235), 1, cv2.LINE_AA)

    if gesture.progress > 0:
        x, y, w = WIDTH // 2 - 120, 94, 240
        cv2.rectangle(preview, (x, y), (x + w, y + 12), (30, 30, 30), -1)
        cv2.rectangle(preview, (x, y), (x + int(w * gesture.progress), y + 12), (40, 40, 235), -1)

    if notice:
        size = cv2.getTextSize(notice, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)[0]
        x = (WIDTH - size[0]) // 2
        cv2.rectangle(preview, (x - 14, HEIGHT - 100), (x + size[0] + 14, HEIGHT - 60),
                      (20, 15, 22), -1)
        cv2.putText(preview, notice, (x, HEIGHT - 73), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (230, 230, 255), 1, cv2.LINE_AA)
    return preview


class Controller:
    """Shared application logic, independent of camera and window I/O."""

    def __init__(self, renderer: EffectRenderer, loop: bool = False, gestures: bool = True,
                 eyes_only: bool = False):
        self.renderer = renderer
        self.animation = Animation(loop=loop and not eyes_only)
        self.eyes_only = eyes_only
        self.mangekyo = False
        self.rinnegan = False
        self.rinnegan_started_at: float | None = None
        self.before_mangekyo = False
        self.pending_mangekyo_sound = False
        self.tsukuyomi_enabled = False
        self.tsukuyomi_from = 0.0
        self.tsukuyomi_changed_at = 0.0
        self.tsukuyomi_started_at = 0.0
        self.last_process_time = 0.0
        self.blink = BlinkDetector()
        self.blink_enabled = True
        self.sound: SoundPlayer | None = None
        self.crow_sound_phase = 0
        self.crow_sound_active = False
        self.renderer.mangekyo = False
        self.renderer.rinnegan = False
        self.gesture = GestureDetector()
        self.gestures_enabled = gestures
        self.show_hud = True
        self.notice = ""
        self.notice_until = 0.0

    def notify(self, message: str, now: float, duration: float = 2.5) -> None:
        self.notice = message
        self.notice_until = now + duration
        print(message)

    def reset(self, now: float) -> None:
        self.animation.reset()
        self.gesture.suppress(now)
        self.stop_crow_sound()

    def stop_crow_sound(self) -> None:
        if self.crow_sound_active and self.sound is not None:
            self.sound.stop_crows()
        self.crow_sound_active = False
        self.crow_sound_phase = 0

    def update_crow_sound(self) -> None:
        if self.sound is None:
            return
        if not self.animation.active or self.eyes_only:
            self.stop_crow_sound()
            return
        elapsed = self.animation.elapsed
        if not self.renderer.crows_visible(elapsed):
            if self.crow_sound_active:
                self.sound.stop_crows()
                self.crow_sound_active = False
            return
        if 1.5 <= elapsed < 2.8 and self.crow_sound_phase == 0:
            self.crow_sound_phase = 1
            self.crow_sound_active = True
            self.sound.play_crows()
        elif 5.0 <= elapsed < 6.0 and self.crow_sound_phase < 2:
            self.crow_sound_phase = 2
            self.crow_sound_active = True
            self.sound.play_crows(returning=True)

    def trigger(self, tracking: Tracking, now: float) -> bool:
        self.stop_crow_sound()
        self.tsukuyomi_enabled = False
        self.tsukuyomi_from = 0.0
        self.renderer.begin(tracking)
        self.animation.start(now)
        self.gesture.suppress(now)
        return True

    def tsukuyomi_amount(self, now: float) -> float:
        target = 1.0 if self.tsukuyomi_enabled else 0.0
        duration = 0.35 if self.tsukuyomi_enabled else 0.30
        progress = ramp(now - self.tsukuyomi_changed_at, 0.0, duration)
        return self.tsukuyomi_from + (target - self.tsukuyomi_from) * progress

    def set_tsukuyomi(self, enabled: bool, now: float) -> None:
        if self.tsukuyomi_enabled == enabled:
            return
        self.tsukuyomi_from = self.tsukuyomi_amount(now)
        self.tsukuyomi_enabled = enabled
        self.tsukuyomi_changed_at = now
        if enabled:
            self.tsukuyomi_started_at = now

    def clear_mangekyo(self, now: float | None = None) -> None:
        self.mangekyo = False
        self.rinnegan = False
        self.rinnegan_started_at = None
        self.renderer.mangekyo = False
        self.renderer.rinnegan = False
        self.pending_mangekyo_sound = False
        self.set_tsukuyomi(False, self.last_process_time if now is None else now)

    def key(self, key: int, tracking: Tracking, now: float) -> None:
        if key in (ord("m"), ord("M")):
            if self.sound is not None:
                self.sound.muted = not self.sound.muted
                if self.sound.muted:
                    self.sound.stop()
                self.notify(f"Sound {'muted' if self.sound.muted else 'enabled'}.", now)
        elif key in (ord("b"), ord("B")):
            self.blink_enabled = not self.blink_enabled
            self.blink.reset()
            self.pending_mangekyo_sound = False
            self.notify(f"Blink trigger {'enabled' if self.blink_enabled else 'disabled'}.", now)
        elif key in (ord("e"), ord("E")) and self.mangekyo:
            name = "Rinnegan" if self.rinnegan else "Mangekyo Sharingan"
            self.clear_mangekyo(now)
            self.eyes_only = False
            self.reset(now)
            self.blink.reset()
            self.notify(f"{name} disabled.", now)
        elif key in (ord("e"), ord("E")):
            self.eyes_only = not self.eyes_only
            self.reset(now)
            if self.eyes_only:
                self.animation.loop = False
            self.notify(f"Sharingan eyes only {'enabled' if self.eyes_only else 'disabled'}.", now)
        elif key == ord(" ") and self.eyes_only:
            name = "Rinnegan" if self.rinnegan else ("Mangekyo Sharingan" if self.mangekyo else "Sharingan eyes only")
            self.clear_mangekyo(now)
            self.eyes_only = False
            self.reset(now)
            self.blink.reset()
            self.notify(f"{name} disabled.", now)
        elif key == ord(" "):
            if self.animation.active or self.animation.next_loop_at is not None:
                self.reset(now)
            else:
                self.trigger(tracking, now)
        elif key in (ord("h"), ord("H")):
            self.show_hud = not self.show_hud
        elif key in (ord("g"), ord("G")):
            self.gestures_enabled = not self.gestures_enabled
            self.gesture.suppress(now)
            self.notify(f"Gesture trigger {'enabled' if self.gestures_enabled else 'disabled'}.", now)
        elif key in (ord("l"), ord("L")):
            if self.eyes_only:
                self.notify("Press E to turn off eyes-only mode before enabling loop mode.", now)
                return
            self.animation.toggle_loop(now)
            self.notify(f"9.5-second loop {'enabled' if self.animation.loop else 'disabled'}.", now)

    def process(self, frame: np.ndarray, tracking: Tracking, now: float) -> np.ndarray:
        self.last_process_time = now
        out = self._process_frame(frame, tracking, now)
        self.update_crow_sound()
        # Reveal Tsukuyomi together with the activation sound when the eyes open.
        if self.mangekyo and not self.pending_mangekyo_sound:
            self.set_tsukuyomi(True, now)
        amount = self.tsukuyomi_amount(now)
        if amount > 0.0 and not self.animation.active:
            return self.renderer.apply_tsukuyomi(
                out, tracking, amount, now - self.tsukuyomi_started_at
            )
        return out

    def _process_frame(self, frame: np.ndarray, tracking: Tracking, now: float) -> np.ndarray:
        blink_event = self.blink.update(
            tracking, now,
            enabled=self.blink_enabled and not self.animation.active,
        )
        if blink_event == "closed":
            if self.rinnegan:
                self.clear_mangekyo(now)
                self.eyes_only = self.before_mangekyo
                self.notify("Rinnegan disabled.", now)
            elif self.mangekyo:
                self.rinnegan = True
                self.rinnegan_started_at = None
                self.pending_mangekyo_sound = True
                self.notify("Rinnegan enabled.", now)
            else:
                self.before_mangekyo = self.eyes_only
                self.mangekyo = True
                self.eyes_only = True
                self.renderer.mangekyo = True
                self.animation.loop = False
                self.pending_mangekyo_sound = True
                self.notify("Mangekyo Sharingan enabled.", now)
            self.reset(now)
        elif blink_event == "opened" and self.pending_mangekyo_sound:
            # Play the activation sound as the eyes open and reveal the pattern.
            self.pending_mangekyo_sound = False
            if self.sound is not None:
                self.sound.play()

        if tracking.face is None and self.pending_mangekyo_sound:
            self.pending_mangekyo_sound = False

        if self.eyes_only:
            if self.rinnegan:
                if self.rinnegan_started_at is None and not self.pending_mangekyo_sound:
                    self.rinnegan_started_at = now
                if self.rinnegan_started_at is not None:
                    progress = ramp(now - self.rinnegan_started_at, 0.0, 0.35)
                    self.renderer.rinnegan = True
                    out = self.renderer.draw_eyes(frame, tracking.face, 1.0, now, tracking.render_blink)
                    if progress < 1.0:
                        self.renderer.rinnegan = False
                        try:
                            previous = self.renderer.draw_eyes(
                                frame, tracking.face, 1.0, now, tracking.render_blink,
                            )
                        finally:
                            self.renderer.rinnegan = True
                        out = mix(previous, out, progress)
                    return out.copy() if out is frame else out

            out = self.renderer.draw_eyes(frame, tracking.face, 1.0, now, tracking.render_blink)
            return out.copy() if out is frame else out

        event = self.animation.update(now)
        if event == "finished":
            self.gesture.suppress(now)
        elif event == "restarted":
            self.stop_crow_sound()
            self.renderer.begin(tracking)
            self.gesture.suppress(now)

        enabled = (
            self.gestures_enabled
            and not self.animation.active
            and self.animation.next_loop_at is None
        )
        active = (
            shinobi_seal(tracking.face, tracking.hands)
            or jutsu_pose(tracking.face, tracking.hands)
        )
        if self.gesture.update(active, now, enabled=enabled):
            self.trigger(tracking, now)

        return self.renderer.render(frame, tracking, self.animation)


def export_demo(path: Path, fps: int, crow_count: int) -> None:
    from demo import DemoScene

    path.parent.mkdir(parents=True, exist_ok=True)
    scene = DemoScene(WIDTH, HEIGHT)
    renderer = EffectRenderer(WIDTH, HEIGHT, crow_count=crow_count)
    animation = Animation()
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create video: {path}")
    try:
        total = int(round(LOOP_DURATION * fps))
        for i in range(total):
            # Begin with half a second of live video; the full cycle is 9.5 seconds.
            cycle = i / fps
            t = cycle - 0.5
            frame, tracking = scene.frame(cycle)
            if 0 <= t < EFFECT_DURATION:
                if not animation.active:
                    renderer.begin(tracking)
                    animation.start(0)
                animation.set_time(t)
            else:
                animation.reset()
            writer.write(renderer.render(frame, tracking, animation))
    finally:
        writer.release()
    print(f"Saved {path} ({LOOP_DURATION:.1f}s, {WIDTH}x{HEIGHT}, {fps} FPS)")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Vanish into a swarm of crows on your virtual webcam.")
    parser.add_argument("--camera", type=camera_argument, default="dji",
                        help="Camera index, 'dji' (default), 'iphone', or 'auto' (prefer iPhone when available)")
    parser.add_argument("--list-cameras", action="store_true", help="List available cameras and exit")
    parser.add_argument("--fps", type=int, choices=(30, 60), default=30, help="Target frame rate (default: 30)")
    parser.add_argument("--no-preview", action="store_true", help="Start with the local preview hidden")
    parser.add_argument("--no-virtual-cam", action="store_true", help="Run without sending to OBS Virtual Camera")
    parser.add_argument("--mirror", action="store_true", help="Mirror the input for both preview and virtual camera")
    parser.add_argument("--loop", action="store_true", help="Repeat the effect every 9.5 seconds after triggering")
    parser.add_argument("--eyes-only", action="store_true", help="Start with only the Sharingan eye effect on live video")
    parser.add_argument("--no-blink", action="store_true", help="Disable the long-blink Mangekyo Sharingan trigger")
    parser.add_argument("--mute", action="store_true", help="Start with sound effects muted")
    parser.add_argument("--sharingan-sound", type=Path, metavar="FILE",
                        help="Use a custom audio file for Mangekyo Sharingan activation")
    parser.add_argument("--no-gestures", action="store_true", help="Disable automatic gesture triggering")
    parser.add_argument("--hide-hud", action="store_true", help="Start with local HUD hidden")
    parser.add_argument("--crows", type=int, default=160, choices=range(45, 251), metavar="45-250",
                        help="Number of crows (default: 56)")
    parser.add_argument("--tracking-width", type=int, default=480,
                        help="Internal MediaPipe width, 256-960 (default: 480)")
    parser.add_argument("--input", type=Path, help="Use a video file as input, looping it")
    parser.add_argument("--demo", action="store_true", help="Use an illustrated scene without a webcam")
    parser.add_argument("--export-demo", type=Path, metavar="MP4", help="Render a 9.5-second demo video and exit")
    args = parser.parse_args(argv)
    if not 256 <= args.tracking_width <= 960:
        parser.error("--tracking-width must be between 256 and 960")
    if args.demo and args.input:
        parser.error("--demo and --input cannot be used together")
    return args


def run(args: argparse.Namespace) -> int:
    camera = None
    video = None
    tracker = None
    virtual = None
    terminal = TerminalKeys()
    sound = None
    preview_visible = False
    scene = None

    try:
        print("Preparing crow genjutsu...")
        renderer = EffectRenderer(WIDTH, HEIGHT, crow_count=args.crows)
        if not args.no_blink:
            from tsukuyomi import TsukuyomiBackground

            renderer.tsukuyomi = TsukuyomiBackground(WIDTH, HEIGHT)
        if args.demo:
            from demo import DemoScene

            scene = DemoScene(WIDTH, HEIGHT)
        else:
            from gestures import Tracker

            tracker = Tracker(WIDTH, HEIGHT, internal_width=args.tracking_width)
            if args.input:
                video = cv2.VideoCapture(str(args.input))
                if not video.isOpened():
                    raise RuntimeError(f"Could not open input video: {args.input}")
            else:
                devices = available_cameras()
                iphone = next((d for d in devices if d.iphone), None)
                if args.camera == "dji":
                    dji = next((d for d in devices if d.dji), None)
                    if dji is None:
                        raise RuntimeError(
                            "DJI Action camera not found. Connect it by USB and enable Webcam mode on the camera."
                        )
                    camera = open_camera(dji, args.fps)
                elif args.camera in ("auto", "iphone"):
                    if iphone is not None:
                        camera = open_camera(iphone, args.fps)
                    else:
                        print(IPHONE_HELP, file=sys.stderr)
                        fallback = next((d for d in devices if d.index == 0), 0)
                        camera = open_camera(fallback, args.fps)
                        print("Waiting for the iPhone camera to become available.")
                else:
                    selected = next((d for d in devices if d.index == args.camera), args.camera)
                    camera = open_camera(selected, args.fps)

        status = "Virtual camera: off"
        if not args.no_virtual_cam:
            try:
                import pyvirtualcam

                kwargs = {"fmt": pyvirtualcam.PixelFormat.BGR}
                if platform.system() == "Darwin":
                    kwargs["backend"] = "obs"
                virtual = pyvirtualcam.Camera(WIDTH, HEIGHT, fps=args.fps, **kwargs)
                status = f"Virtual camera: {virtual.device}"
                print(status)
            except Exception as exc:
                status = "Virtual camera: unavailable (preview only)"
                print(f"Could not start OBS Virtual Camera: {exc}", file=sys.stderr)
                print("See README.md for OBS setup. Continuing with local preview.", file=sys.stderr)

        controller = Controller(renderer, loop=args.loop, gestures=not args.no_gestures,
                                eyes_only=args.eyes_only)
        controller.show_hud = not args.hide_hud
        controller.blink_enabled = not args.no_blink
        sound = SoundPlayer(custom=args.sharingan_sound, muted=args.mute, enable_crows=True)
        controller.sound = sound

        def set_preview(visible: bool) -> None:
            nonlocal preview_visible
            if visible == preview_visible:
                return
            if visible:
                cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(WINDOW, WIDTH, HEIGHT)
            else:
                cv2.destroyWindow(WINDOW)
                cv2.waitKey(1)
            preview_visible = visible

        initial_preview = not args.no_preview or (virtual is None and not args.no_virtual_cam)
        if virtual is None and args.no_virtual_cam and args.no_preview:
            print("Both preview and virtual camera are disabled. Enable at least one.", file=sys.stderr)
            return 2
        set_preview(initial_preview)
        terminal.open()

        print("Controls: SPACE trigger/reset | E eyes only | B blink | M mute | H HUD | P preview | L loop | G gestures | C camera | Q quit")
        print("Keys work in the preview window or in this terminal.")

        auto_iphone = (
            camera is not None
            and args.camera in ("auto", "iphone")
            and platform.system() == "Darwin"
        )
        if auto_iphone:
            initial_iphone = next((d for d in available_cameras() if d.iphone), None)
            if initial_iphone is not None and camera.index == initial_iphone.index:
                auto_iphone = False
        next_camera_check = time.perf_counter() + 2.0

        def switch_camera(device: CameraDevice) -> bool:
            nonlocal camera
            if camera is None:
                return False
            old_devices = available_cameras()
            old_index = camera.index
            old_name = camera.name
            previous_device = next((d for d in old_devices if d.name == old_name), None)
            camera.close()
            camera = None
            try:
                camera = open_camera(device, args.fps)
                # Confirm that the new camera delivers a frame before keeping it.
                camera.read()
            except RuntimeError as exc:
                if camera is not None:
                    camera.close()
                camera = None
                restored = previous_device if previous_device is not None else old_index
                camera = open_camera(restored, args.fps)
                controller.notify(f"Could not switch camera: {exc}", time.perf_counter(), 5.0)
                return False
            if tracker is not None:
                tracker.stabilizer.reset()
                tracker.eye_visibility.reset()
                tracker.latest_hands = []
                tracker.latest_hand_time = -1.0
            controller.blink.reset()
            controller.notify(f"Camera: {camera.name}", time.perf_counter(), 3.0)
            return True

        started = time.perf_counter()
        previous = started
        next_frame = started
        fps = float(args.fps)
        first = True
        preview_shown_at = 0.0

        while True:
            if auto_iphone and camera is not None and time.perf_counter() >= next_camera_check:
                next_camera_check = time.perf_counter() + 2.0
                iphone = next((d for d in available_cameras() if d.iphone), None)
                if iphone is not None:
                    auto_iphone = not switch_camera(iphone)
                    next_camera_check = time.perf_counter() + 10.0

            if scene is not None:
                now_demo = time.perf_counter() - started
                frame, tracking = scene.frame(now_demo)
            else:
                if camera is not None:
                    frame = camera.read()
                else:
                    assert video is not None
                    ok, frame = video.read()
                    if not ok:
                        video.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = video.read()
                    if not ok:
                        raise RuntimeError("Could not read frames from the input video.")
                frame = fit_frame(frame)
                if args.mirror:
                    frame = cv2.flip(frame, 1)

            now = time.perf_counter()
            dt = max(1e-4, now - previous)
            previous = now
            fps = 0.9 * fps + 0.1 * min(120.0, 1.0 / dt)

            if tracker is not None:
                tracking = tracker.process(
                    frame,
                    now,
                    dt,
                    detect_hands=(
                        controller.mangekyo
                        or controller.tsukuyomi_amount(now) > 0.0
                        or (
                            not controller.eyes_only
                            and (
                                controller.animation.stage in (Stage.ACTIVATE, Stage.DISSOLVE, Stage.REASSEMBLE)
                                or (controller.gestures_enabled and not controller.animation.active)
                            )
                        )
                    ),
                    refine_face=controller.animation.active or controller.eyes_only,
                )

            if first:
                first = False
                fps = float(args.fps)

            keys = terminal.poll()
            if preview_visible:
                key = cv2.waitKeyEx(1)
                if 0 <= key <= 255:
                    keys.append(key)

            quit_requested = False
            for key in keys:
                if key in (ord("q"), ord("Q"), 27):
                    quit_requested = True
                elif key in (ord("c"), ord("C")) and camera is not None:
                    devices = [d for d in available_cameras() if "desk view" not in d.name.lower()]
                    if len(devices) < 2:
                        controller.notify(
                            "No other camera found. Connect your iPhone with Continuity Camera.",
                            now, 4.0,
                        )
                        print(IPHONE_HELP)
                    else:
                        auto_iphone = False
                        current_iphone = any(d.iphone and d.name == camera.name for d in devices)
                        iphone = next((d for d in devices if d.iphone), None)
                        if iphone is not None and not current_iphone:
                            target_camera = iphone
                        else:
                            positions = [i for i, d in enumerate(devices) if d.name == camera.name]
                            position = positions[0] if positions else 0
                            target_camera = devices[(position + 1) % len(devices)]
                        switch_camera(target_camera)
                elif key in (ord("p"), ord("P")):
                    if preview_visible and virtual is None:
                        controller.notify("Preview stays open because virtual camera output is off.", now)
                    else:
                        set_preview(not preview_visible)
                        print(f"Preview {'shown' if preview_visible else 'hidden'}.")
                else:
                    controller.key(key, tracking, now)
            if quit_requested:
                break

            output = np.ascontiguousarray(controller.process(frame, tracking, now), dtype=np.uint8)
            if virtual is not None:
                try:
                    virtual.send(output)
                except Exception as exc:
                    print(f"Virtual camera stopped: {exc}", file=sys.stderr)
                    virtual.close()
                    virtual = None
                    status = "Virtual camera: disconnected (preview only)"
                    set_preview(True)

            if preview_visible:
                notice = controller.notice if now < controller.notice_until else ""
                preview = draw_preview(
                    output, tracking, controller.animation,
                    controller.gesture, now, fps, controller.show_hud,
                    f"{status}    Camera: {camera.name}" if camera is not None else status,
                    notice,
                    eyes_only=controller.eyes_only,
                    mangekyo=controller.mangekyo,
                    rinnegan=controller.rinnegan,
                )
                cv2.imshow(WINDOW, preview)
                if preview_shown_at == 0:
                    preview_shown_at = now
                elif now - preview_shown_at > 1.0:
                    try:
                        closed = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
                    except cv2.error:
                        closed = True
                    if closed:
                        break

            # Pace every mode consistently, including when the virtual camera is off.
            interval = 1.0 / args.fps
            next_frame += interval
            current = time.perf_counter()
            if next_frame < current - interval:
                next_frame = current
            delay = next_frame - current
            if delay > 0:
                time.sleep(delay)

        return 0
    finally:
        terminal.close()
        if sound is not None:
            sound.close()
        if camera is not None:
            camera.close()
        if video is not None:
            video.release()
        if tracker is not None:
            tracker.close()
        if virtual is not None:
            virtual.close()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list_cameras:
        devices = available_cameras()
        for device in devices:
            suffix = " (iPhone)" if device.iphone else ""
            print(f"{device.index}: {device.name}{suffix}")
        if not devices:
            print("No cameras found.")
        return 0
    try:
        if args.export_demo:
            export_demo(args.export_demo, args.fps, args.crows)
            return 0
        return run(args)
    except KeyboardInterrupt:
        return 0
    except (RuntimeError, FileNotFoundError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
