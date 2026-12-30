"""Threaded webcam reader that always hands out the newest frame."""
import threading
import time

import cv2


class Camera:
    def __init__(self, index=0, width=1280, height=720, fps=30):
        self.index, self.width, self.height, self.fps = index, width, height, fps
        self._cap = None
        self._frame = None
        self._seq = 0
        self._cond = threading.Condition()
        self._running = False
        self._thread = None

    def _open(self):
        cap = cv2.VideoCapture(self.index, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def start(self):
        self._cap = self._open()
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open camera {self.index} (is another app using it?)")
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _loop(self):
        failures = 0
        while self._running:
            ok, frame = self._cap.read()
            if not ok:
                failures += 1
                if failures > 30:  # unplugged or suspended: reopen
                    self._cap.release()
                    time.sleep(1.0)
                    self._cap = self._open()
                    failures = 0
                time.sleep(0.02)
                continue
            failures = 0
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()

    def read(self, last_seq=0, timeout=0.2):
        """Return (seq, frame) newer than last_seq, or (last_seq, None)."""
        with self._cond:
            self._cond.wait_for(lambda: self._seq > last_seq, timeout)
            if self._seq <= last_seq:
                return last_seq, None
            return self._seq, self._frame

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        if self._cap and not (self._thread and self._thread.is_alive()):
            self._cap.release()
