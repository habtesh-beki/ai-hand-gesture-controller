"""Record labelled landmark samples.   python -m src.ml.collect

1-9 choose a gesture, R start/stop a recording, ESC quit. Every start/stop is one
"recording"; record each gesture at least 3 times, changing position and angle.
"""
import time
from collections import Counter

import cv2
import numpy as np

from ..camera.capture import Camera
from ..config import ROOT, load_config, resolve
from ..gesture_recognition.gestures import LABELS, Gesture
from ..hand_tracking.tracker import ActiveHandSelector, HandTracker
from ..visualization.overlay import draw_hand, text
from . import dataset

CLASSES = [Gesture.NONE, Gesture.POINT, Gesture.PINCH, Gesture.RIGHT_PINCH, Gesture.SCROLL,
           Gesture.OPEN_PALM, Gesture.FIST, Gesture.THUMB_UP, Gesture.THUMB_DOWN]
INTERVAL, MIN_CHANGE = 0.1, 0.02


def main():
    cfg = load_config()
    out = ROOT / "data" / "raw" / f"samples_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    camera = Camera(cfg.camera.index, cfg.camera.width, cfg.camera.height, cfg.camera.fps).start()
    tracker = HandTracker(resolve(cfg.tracking.model_path), 1)
    selector = ActiveHandSelector()
    label, recording, counts = CLASSES[0], None, Counter()
    last_time, last_shape, seq = 0.0, None, 0
    try:
        while True:
            seq, frame = camera.read(seq)
            if frame is None:
                if cv2.waitKey(1) & 0xFF == 27:
                    break
                continue
            frame = cv2.flip(frame, 1) if cfg.camera.mirror else frame.copy()
            now = time.monotonic()
            hand = selector.select(tracker.detect(frame, now))
            if hand is not None:
                draw_hand(frame, hand, True)
                shape = dataset.normalize(hand.world, hand.label)
                changed = last_shape is None or np.abs(shape - last_shape).mean() > MIN_CHANGE
                if recording and changed and now - last_time >= INTERVAL:
                    dataset.append(out, [[label.value, recording, hand.label,
                                          *map(float, hand.world.ravel())]])
                    counts[label] += 1
                    last_time, last_shape = now, shape
            text(frame, f"{'REC' if recording else 'idle'}: {LABELS[label]}", (20, 40), 1.0,
                 (60, 60, 255) if recording else (255, 255, 255))
            for i, g in enumerate(CLASSES):
                text(frame, f"{i + 1} {LABELS[g]}: {counts[g]}", (20, 80 + 28 * i), 0.6)
            cv2.imshow("Collect gestures", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if ord("1") <= key < ord("1") + len(CLASSES) and not recording:
                label = CLASSES[key - ord("1")]
            elif key == ord("r"):
                recording = None if recording else f"{label.value}-{time.time_ns()}"
                last_shape = None
    finally:
        camera.stop()
        tracker.close()
        cv2.destroyAllWindows()
    print(f"saved {sum(counts.values())} samples to {out}" if counts else "nothing recorded")


if __name__ == "__main__":
    main()
