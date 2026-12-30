# AI Hand Gesture Computer Controller

Control a Fedora desktop with a webcam: MediaPipe Hand Landmarker, geometric
gesture recognition (optionally a Random Forest you train), real mouse input and
PipeWire volume. Everything runs locally.

## Quick start

Needs Fedora (or another Linux with PipeWire), a webcam and Python 3.11.

    scripts/setup.sh                              # venv, dependencies, hand model
    .venv/bin/python scripts/check_mouse.py       # does the pointer move? (see below)
    ./run.sh --no-control                         # practise: recognition only
    ./run.sh                                      # real control, starts PAUSED

Press SPACE (window focused) or hold an open palm for 2 s to start.

## Mouse input on Wayland

`control.backend: auto` uses `uinput` if `/dev/uinput` is writable, else PyAutoGUI.

| backend | setup | notes |
|---|---|---|
| pyautogui | none | Goes through XWayland; GNOME asks to allow remote interaction. PyAutoGUI's failsafe is enabled, but on Wayland it only sees your physical mouse reliably over XWayland windows. |
| uinput | `scripts/setup_uinput.sh` (sudo) | Kernel virtual pointer, works everywhere. No corner failsafe: Wayland hides the real pointer position. Lets programs you run inject input. Undo with `--remove`. Single monitor assumed. |

## Gestures

| Gesture | How | Action |
|---|---|---|
| Point | index up, others curled | move cursor |
| Pinch | thumb + index tips | left click (once per pinch) |
| Middle pinch | thumb + middle tips, **ring finger open** | right click |
| Two fingers | index + middle up, move hand up/down | scroll |
| Fist | hold 0.3 s, move, open | drag and drop |
| Thumb up / down | thumb vertical, others curled | volume up / down (capped at 100%) |
| Open palm | show | neutral; hold 2 s to pause/resume |

Priority when poses overlap: pinch, middle pinch, thumbs, fist, open palm,
scroll, point.

## Keys and safety

- `ESC`/`q` quit, `SPACE`/`p` pause, `c` calibrate, `x` reset calibration, `g` guide.
- Keys work only while the app window has focus. After clicking elsewhere, use
  the open palm, or bind `scripts/ctl.sh pause` and `scripts/ctl.sh stop` to GNOME
  shortcuts (Settings > Keyboard > Custom Shortcuts). Ctrl+C in the terminal also quits.
- Removing your hand stops all actions; a drag is released after 0.25 s.
- Mouse buttons are released on pause, quit and errors. A hard kill (`kill -9`)
  skips cleanup.

## Calibration

Press `c`, then point at the top-left, top-right, bottom-right and bottom-left of
the area you find comfortable, holding still at each. Saved to
`config/calibration.yaml`. No clicks happen while calibrating.

## Configuration

All settings are in `config/config.yaml`, with comments: camera, sensitivity,
smoothing, pinch thresholds, cooldowns, scroll speed, volume step, confidence.

## Custom ML classifier (optional)

    .venv/bin/python -m src.ml.collect    # 1-9 pick gesture, r start/stop recording
    .venv/bin/python -m src.ml.train      # report + confusion matrix in data/processed/

Record each gesture at least 3 times (different positions and angles), including
`Neutral` with relaxed and in-between hands. Cross-validation splits by
recording, never by frame. The scores describe you, your camera and your room.
Then set `gestures.classifier: ml`. Without a model the app uses the rules.

## Recording tips (TikTok)

Light your hand from the front; a dim room drops the camera to about 10 FPS.
Use a plain background. `ui.always_on_top: true` keeps the window visible, and
GNOME's screen recorder (PrtSc) captures it along with the desktop.

## Tests

    scripts/get_test_images.sh      # Google's sample hand photos
    .venv/bin/python -m pytest

Unit tests use constructed hand poses and fake mouse/volume objects, so they send
no input. `test_real_images.py` runs the real model on photos.

## Layout

    src/camera  hand_tracking  gesture_recognition  ml  mouse_control
        system_control  visualization  controller.py  pipeline.py  main.py
