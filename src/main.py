"""AI Hand Gesture Computer Controller.   python -m src.main"""
import argparse
import os
import signal
import sys
import time
from pathlib import Path

import cv2

from .camera.capture import Camera
from .config import ROOT, load_config, resolve
from .controller import Controller
from .gesture_recognition.gestures import Gesture
from .hand_tracking.tracker import ActiveHandSelector, HandTracker
from .ml.predictor import load_classifier
from .mouse_control.backends import create_backend
from .mouse_control.mapping import Calibrator, ScreenMapper
from .pipeline import observe
from .system_control.volume import Volume
from .visualization.overlay import Overlay

WINDOW = "AI Hand Gesture Controller"
PID_FILE = Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp")) / "hand-gesture-controller.pid"


class NullMouse:
    """--no-control: show recognition without touching the computer."""
    name = "off"

    def __init__(self):
        from .mouse_control.backends import screen_size
        self.screen = screen_size()

    def position(self):
        return (0, 0)

    def move(self, x, y): pass
    def down(self, button="left"): pass
    def up(self, button="left"): pass
    def scroll(self, steps): pass
    def close(self): pass


class NullVolume(Volume):
    def change(self, direction):
        return None


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--camera", type=int)
    ap.add_argument("--no-control", action="store_true", help="recognition only")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config(args.config)
    model = resolve(cfg.tracking.model_path)
    if not model.exists():
        sys.exit(f"missing {model}; run scripts/setup.sh")

    flags = {"quit": False, "toggle": False}
    signal.signal(signal.SIGINT, lambda *_: flags.update(quit=True))
    signal.signal(signal.SIGTERM, lambda *_: flags.update(quit=True))
    signal.signal(signal.SIGUSR1, lambda *_: flags.update(toggle=True))

    camera = tracker = controller = None
    try:
        camera = Camera(cfg.camera.index if args.camera is None else args.camera,
                        cfg.camera.width, cfg.camera.height, cfg.camera.fps).start()
        tracker = HandTracker(model, cfg.tracking.max_hands, cfg.tracking.detection_confidence,
                              cfg.tracking.presence_confidence, cfg.tracking.tracking_confidence)
        mouse = NullMouse() if args.no_control else create_backend(cfg.control.backend)
        volume_type = NullVolume if args.no_control else Volume
        volume = volume_type(cfg.volume.step_percent, cfg.volume.max_percent)
        mapper = ScreenMapper(mouse.screen, cfg.cursor.region, cfg.cursor.sensitivity,
                              resolve(cfg.cursor.calibration_file))
        controller = Controller(cfg, mouse, volume, mapper)
        classifier = load_classifier(cfg, ROOT / "models" / "gesture_rf.joblib")
        PID_FILE.write_text(str(os.getpid()))
        print(f"mouse: {mouse.name} | screen: {mouse.screen} | volume: {volume.level}")
        loop(cfg, camera, tracker, controller, classifier, flags)
    finally:
        # Order matters: release mouse buttons first, whatever went wrong.
        if controller:
            controller.shutdown()
        if camera:
            camera.stop()
        if tracker:
            tracker.close()
        cv2.destroyAllWindows()
        if PID_FILE.exists() and PID_FILE.read_text() == str(os.getpid()):
            PID_FILE.unlink()


def window_closed():
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:  # Qt raises once the window has been destroyed
        return True


def loop(cfg, camera, tracker, controller, classifier, flags):
    selector = ActiveHandSelector(cfg.tracking.preferred_hand)
    overlay = Overlay(cfg.ui.show_guide)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 960, 540)
    if cfg.ui.always_on_top:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)

    calibrator = None
    seq, fps, previous_time, last_volume_poll = 0, 0.0, None, 0.0
    last_frame_time = time.monotonic()
    shown = False
    while not flags["quit"]:
        seq, frame = camera.read(seq)
        now = time.monotonic()
        if flags["toggle"]:
            flags["toggle"] = False
            controller.toggle_pause()

        if frame is None:  # camera stalled: treat as lost hand
            if now - last_frame_time > cfg.control.lost_grace:
                controller.update(None, now)
        else:
            last_frame_time = now
            frame = cv2.flip(frame, 1) if cfg.camera.mirror else frame.copy()
            brightness = float(frame[::16, ::16].mean())
            detect_on = frame
            if cfg.camera.enhance_low_light and brightness < cfg.camera.low_light_level:
                lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
                lab[:, :, 0] = clahe.apply(lab[:, :, 0])
                detect_on = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

            hands = tracker.detect(detect_on, now)
            active = selector.select(hands)
            obs = None
            if active is not None:
                obs = observe(active, cfg, controller.gesture, classifier)

            if calibrator is None:
                controller.update(obs, now)
            else:  # no computer actions while calibrating
                calibrator.update(obs.tip if obs and obs.raw == Gesture.POINT else None, now)
                if calibrator.done:
                    ok = controller.mapper.calibrate(calibrator.points)
                    controller.action = "Calibrated" if ok else "Calibration failed: area too small"
                    calibrator = None

            if previous_time is not None:
                instant = 1.0 / max(now - previous_time, 1e-6)
                fps = instant if not fps else 0.9 * fps + 0.1 * instant
            previous_time = now
            if now - last_volume_poll > 2.0:  # follow changes made elsewhere
                controller.volume.refresh()
                last_volume_poll = now

            overlay.draw(frame, hands=hands, active=active, obs=obs, controller=controller,
                         fps=fps, now=now, mapper=controller.mapper, calibrator=calibrator,
                         mode="ml" if classifier else "rules", backend=controller.mouse.name,
                         brightness=brightness, low_light=cfg.camera.low_light_level)
            cv2.imshow(WINDOW, frame)
            shown = True

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        if key in (ord(" "), ord("p")):
            controller.toggle_pause()
        elif key == ord("c"):
            controller.release()
            calibrator = None if calibrator else Calibrator()
        elif key == ord("x"):
            controller.mapper.reset()
            controller.action = "Calibration reset"
        elif key == ord("g"):
            overlay.show_guide = not overlay.show_guide
        if shown and window_closed():
            break


if __name__ == "__main__":
    main()
