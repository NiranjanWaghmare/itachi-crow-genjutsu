"""Offline activation sound and nonblocking local playback."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np


LOCAL_SOUND = Path(__file__).resolve().parent / "local_audio" / "sharingan.wav"
CROW_DISAPPEAR_SOUND = Path(__file__).resolve().parent / "audio" / "crow_disappear.wav"
CROW_RETURN_SOUND = Path(__file__).resolve().parent / "audio" / "crow_return.wav"


def synthesize_activation(path: Path) -> None:
    """Create an original anime-style activation sound."""
    rate = 44100
    duration = 1.35
    t = np.arange(int(rate * duration), dtype=np.float32) / rate
    rng = np.random.default_rng(24)

    # Rising airy sweep leading into a sharp metallic ring.
    noise = rng.standard_normal(len(t)).astype(np.float32)
    spectrum = np.fft.rfft(noise)
    freq = np.fft.rfftfreq(len(t), 1 / rate)
    band = np.exp(-0.5 * ((np.log(np.maximum(freq, 1)) - np.log(2400)) / 0.85) ** 2)
    air = np.fft.irfft(spectrum * band, n=len(t)).astype(np.float32)
    air /= max(float(np.max(np.abs(air))), 1e-6)
    sweep = air * np.exp(-0.5 * ((t - 0.13) / 0.075) ** 2)

    hit = np.maximum(t - 0.12, 0)
    gate = np.clip((t - 0.12) / 0.008, 0, 1)
    ring = np.zeros_like(t)
    for frequency, amplitude, decay in (
        (1568, 0.32, 0.48),
        (2093, 0.25, 0.40),
        (2637, 0.18, 0.32),
        (3136, 0.13, 0.25),
        (4186, 0.08, 0.16),
        (784, 0.16, 0.55),
    ):
        phase = 2 * np.pi * (frequency * hit + 18 * (1 - np.exp(-hit * 18)))
        ring += amplitude * np.sin(phase) * np.exp(-hit / decay)
    ring *= gate

    bass_phase = 2 * np.pi * (48 * hit + 65 * (1 - np.exp(-hit * 12)) / 12)
    bass = 0.65 * np.sin(bass_phase) * np.exp(-hit / 0.22) * gate

    dry = 0.42 * sweep + ring + bass
    stereo = np.zeros((len(t), 2), np.float32)
    stereo[:, 0] = dry
    stereo[:, 1] = dry
    for delay, gain, channel in ((0.085, 0.25, 0), (0.125, 0.25, 1),
                                 (0.21, 0.13, 0), (0.26, 0.13, 1)):
        offset = int(delay * rate)
        stereo[offset:, channel] += dry[:-offset] * gain

    fade = np.clip((duration - t) / 0.15, 0, 1)
    stereo *= fade[:, None]
    stereo *= 0.72 / max(float(np.max(np.abs(stereo))), 1e-6)
    pcm = (stereo * 32767).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm.tobytes())


class SoundPlayer:
    def __init__(self, custom: Path | None = None, muted: bool = False,
                 enable_crows: bool = False):
        self.muted = muted
        self.process: subprocess.Popen | None = None
        self.temp: tempfile.TemporaryDirectory | None = None
        self.warned = False
        self.crows: SoundPlayer | None = None

        if custom is None and LOCAL_SOUND.is_file():
            custom = LOCAL_SOUND

        if custom is not None:
            if not custom.is_file():
                raise RuntimeError(f"Sound file not found: {custom}")
            self.path = custom.resolve()
        else:
            self.temp = tempfile.TemporaryDirectory(prefix="itachi-sound-")
            self.path = Path(self.temp.name) / "activation.wav"
            synthesize_activation(self.path)

        if enable_crows:
            self.crows = SoundPlayer(custom=CROW_DISAPPEAR_SOUND, muted=muted)

    def play_crows(self, returning: bool = False) -> None:
        if self.crows is None or self.muted:
            return
        self.crows.muted = self.muted
        self.crows.stop()
        self.crows.path = CROW_RETURN_SOUND if returning else CROW_DISAPPEAR_SOUND
        self.crows.play()

    def stop_crows(self) -> None:
        if self.crows is not None:
            self.crows.stop()

    def play(self) -> None:
        if self.muted:
            return
        self.stop()
        try:
            if sys.platform == "darwin":
                command = ["/usr/bin/afplay", str(self.path)]
            elif shutil.which("ffplay"):
                command = ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(self.path)]
            elif sys.platform == "win32":
                import winsound

                winsound.PlaySound(str(self.path), winsound.SND_FILENAME | winsound.SND_ASYNC)
                return
            else:
                raise RuntimeError("No supported audio player found.")
            self.process = subprocess.Popen(
                command, stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except (OSError, RuntimeError) as exc:
            if not self.warned:
                print(f"Could not play sound: {exc}", file=sys.stderr)
                self.warned = True

    def stop(self) -> None:
        # Muting stops every sound; starting a new activation sound only
        # replaces the previous activation sound.
        if self.muted:
            self.stop_crows()
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=0.2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process = None

    def close(self) -> None:
        self.stop()
        if self.crows is not None:
            self.crows.close()
            self.crows = None
        if self.temp is not None:
            self.temp.cleanup()
            self.temp = None
