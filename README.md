# Itachi Crow Genjutsu

Turn your live webcam into a crow genjutsu effect. Your own face gets red Sharingan eyes, your body dissolves into a swarm of crows, leaving the red sky and moon. Then the crows bring you back into the current live video, wherever you are.

![Effect sequence on the optional illustrated demo](docs/preview.jpg)

The default command uses your real webcam. The image above shows the optional `--demo` mode.

## Setup

Requires an Apple Silicon Mac and Python 3.11 or 3.12. If you need Python:

```bash
brew install python@3.12
```

From this project folder, run:

```bash
./setup.sh
```

This creates `.venv` and installs `requirements.txt`. You can also install manually:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

All MediaPipe models are included in `models/`, and all visual effects are generated procedurally. After installing the Python packages, the app works offline.

## Set up OBS Virtual Camera on macOS

1. Install [OBS Studio](https://obsproject.com/download) 30 or newer and move it to Applications.
2. Open OBS and click **Start Virtual Camera** in the Controls panel.
3. If macOS asks you to allow the OBS camera extension, approve it. Depending on your macOS version, this is under **System Settings → General → Login Items & Extensions → Camera Extensions**, or **System Settings → Privacy & Security**. Restart the Mac if macOS requests it.
4. In OBS, click **Stop Virtual Camera**, then quit OBS. This app sends its frames directly to the OBS virtual camera.
5. Start this app:

   ```bash
   source .venv/bin/activate
   python main.py
   ```

6. Allow camera access for your terminal or editor if macOS asks.
7. In Google Meet, open **Settings → Video** and select **OBS Virtual Camera**. In Zoom, open **Settings → Video** and select **OBS Virtual Camera** as the camera.

Output is 1280×720 at 30 FPS by default. Use `python main.py --fps 60` for 60 FPS; your webcam must support that frame rate to provide 60 unique frames per second.

## Use it with your face

1. Launch `python main.py`. The app starts directly with your DJI Action camera, which may appear as **UVC Camera**, and stays on that camera even when your iPhone is available. Connect the DJI camera by USB and enable its Webcam mode.
2. Raise one hand in a Naruto shinobi seal for about 0.35 seconds: point your index and middle fingers upward together, and fold your ring finger and little finger. Hold the hand beside your face, in front of it, or at chest level. You can also hold your index finger in front of your lips or press **Space**.
3. After about 6 seconds, the effect returns to your current live camera feed and stays there until you trigger it again.

Close both eyes for half a second to activate Itachi's Mangekyo Sharingan. When you open your eyes, an activation sound plays and the background changes to the Tsukuyomi image in `local_assets/tsukuyomi.png`. You can replace this local image with another one; if the file is absent, the app generates a Tsukuyomi-style background. The `local_assets/` folder is excluded from Git. It uses the same orange-red moon as the disappearing effect, fixed on the right side of the sky and spanning 30 percent of the screen width. You remain visible in your natural colors.

Close both eyes for half a second again to evolve both eyes into purple Rinnegan like Sasuke's. A third half-second blink turns the effect off and restores the previous view. You can also press **Space** or **E** to turn it off at any stage. Normal short blinks are ignored.

The app automatically plays `local_audio/sharingan.wav` when that file exists. This local audio folder is excluded from Git. If the file is absent, the app generates an original anime-style sound. To use another audio file, run `python main.py --sharingan-sound /path/to/sound.wav`. Sound plays through your computer's speakers.

A short sound of crow calls, wing flaps, and a whoosh plays when you turn black and the crows appear. Another short crow sound plays when the crows bring you back. These sounds stop when no crows are visible. The swarm mixes four crow designs, all with red eyes. Press **M** to mute or unmute all sound effects.

All HUD text appears only in the local preview.

## Controls

Keys work while the preview window or the launching terminal is focused.

| Key | Action |
| --- | --- |
| **Space** | Start the effect; press again to reset immediately to live video |
| **E** | Toggle Sharingan eyes only on the live camera feed; press **E** again to turn them off |
| **B** | Enable or disable the long-blink Mangekyo Sharingan trigger |
| **M** | Mute or unmute sound effects |
| **H** | Hide or show all local HUD text |
| **P** | Hide or show the local preview; press **P** in the terminal to bring it back |
| **L** | Toggle a repeating 9.5-second loop: 6.05 seconds of effect followed by live video until the next cycle |
| **G** | Enable or disable gesture triggering |
| **C** | Switch cameras; switches to the iPhone when it is available |
| **Q** / **Esc** | Quit |

## Options

```bash
python main.py --camera dji        # Use the DJI Action camera (default)
python main.py --camera iphone     # Use the iPhone camera
python main.py --camera 0          # Use a specific webcam
python main.py --list-cameras      # List available cameras
python main.py --fps 60            # Target 60 FPS
python main.py --mirror            # Mirror both the preview and outgoing video
python main.py --loop              # Repeat after the first trigger
python main.py --eyes-only         # Show only Sharingan eyes on live video
python main.py --sharingan-sound sound.wav  # Use a custom activation sound
python main.py --mute              # Start with sound muted
python main.py --no-blink          # Disable the long-blink trigger
python main.py --no-preview        # Start without the preview window
python main.py --no-virtual-cam    # Local preview only
python main.py --crows 160         # 45 to 250 crows; default 160
python main.py --demo --no-virtual-cam
python main.py --export-demo demo.mp4
python main.py --input recording.mp4
```

Run `python main.py --help` for the full list.

## Animation

| Stage | Time | Effect |
| --- | --- | --- |
| Idle | Until triggered | Live webcam |
| Genjutsu activate | 0.0–1.5 s | Red eyes and a crimson sky |
| Crow swarm and dissolve | 1.5–2.8 s | You turn into a completely black silhouette as crows burst outward and you dissolve |
| Vanished | 2.8–5.0 s | Red sky and moon with falling feathers |
| Reassemble and reset | 5.0–6.05 s | Crows return and you reappear directly in the live camera feed |

## Performance

MediaPipe processes frames at 480 pixels wide by default. During the effect, a detailed crop of the face refines the iris positions so the Sharingan stays centered on each pupil and inside the eyelids. Face tracking and segmentation run in parallel, and hand tracking runs asynchronously. Masks are smoothed at the lower resolution and upscaled to 1280×720. If you need more performance, try `--tracking-width 320`.

## Troubleshooting

- **Wrong webcam:** run `python main.py --list-cameras` and choose a camera with `--camera`.
- **iPhone camera missing:** turn on Wi-Fi and Bluetooth on both devices and sign in to the same Apple Account. On the iPhone, enable **Settings → General → AirPlay & Continuity → Continuity Camera**. Lock the iPhone and place it near the Mac, preferably in landscape orientation, or connect it by USB. Start the app with `--camera iphone` to use it.
- **Camera won't open:** enable access in **System Settings → Privacy & Security → Camera** for the app that launched Python, then restart that app.
- **OBS Virtual Camera is unavailable:** repeat the OBS setup steps above. Make sure OBS itself has stopped its virtual camera before launching this app.
- **Meeting app doesn't list the camera:** start this app first, then restart the meeting app or browser.
- **Your outline looks uneven:** improve the lighting and keep some contrast between yourself and the room behind you.
- **Gesture doesn't trigger:** face the camera and raise your hand with your index and middle fingers together, folding your ring finger and little finger. Space always provides a manual trigger.

## Project files

```text
main.py           Camera, virtual output, preview, and controls
effects.py        Animation timeline, sky, eyes, and particle rendering
gestures.py       MediaPipe tracking, mask smoothing, and gesture detection
sprites.py        Procedural crows, feathers, eyes, and sky
tsukuyomi.py      Local or procedural Tsukuyomi background
demo.py           Optional illustrated scene
models/           Bundled MediaPipe models
tests/            Automated tests
requirements.txt  Python dependencies
setup.sh          One-command setup
```

Run the tests with:

```bash
source .venv/bin/activate
python -m unittest discover -s tests -v
```

This is an unofficial fan project.
