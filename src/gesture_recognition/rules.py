"""Rule-based classifier. One independent function per gesture, each returning a
confidence in 0..1 (0 = not this gesture). classify() applies the priority order."""
from .gestures import Gesture

MIN_REACH = 0.60  # a pinching fingertip is held away from the palm; a fist's is not
THUMB_VERTICAL = 0.75


def _ext(f, *names):
    return min(f.extended[n] for n in names)


def _curl(f, *names):
    return min(1.0 - f.extended[n] for n in names)


def _decide(*scores):
    weakest = min(scores)
    return weakest if weakest >= 0.5 else 0.0


def pinch(f, cfg, active=False):
    limit = cfg.pinch_off if active else cfg.pinch_on
    if f.pinch > limit or f.reach["index"] < MIN_REACH or f.pinch > f.right_pinch:
        return 0.0
    return max(0.5, 1.0 - 0.5 * f.pinch / limit)


def right_pinch(f, cfg, active=False):
    # The ring finger must stay open. A pointing hand with the thumb resting on
    # the curled middle finger therefore cannot right-click by accident.
    limit = cfg.right_pinch_off if active else cfg.right_pinch_on
    if (f.right_pinch > limit or f.right_pinch >= f.pinch
            or f.reach["middle"] < MIN_REACH or f.extended["ring"] < 0.5):
        return 0.0
    return max(0.5, 1.0 - 0.5 * f.right_pinch / limit)


def _thumb_vertical(f, sign):
    if (f.thumb_up * sign < THUMB_VERTICAL or f.thumb_clear * sign < 0.15
            or f.thumb_out < 0.5):
        return 0.0
    return _decide(_curl(f, "index", "middle", "ring", "pinky"), f.thumb_out,
                   min(1.0, 0.5 + (f.thumb_up * sign - THUMB_VERTICAL) * 2.5))


def thumb_up(f):
    return _thumb_vertical(f, 1)


def thumb_down(f):
    return _thumb_vertical(f, -1)


def fist(f):
    return _decide(_curl(f, "index", "middle", "ring", "pinky"))


def open_palm(f):
    return _decide(_ext(f, "index", "middle", "ring", "pinky"), f.thumb_out)


def scroll(f):
    return _decide(_ext(f, "index", "middle"), _curl(f, "ring", "pinky"))


def point(f):
    return _decide(_ext(f, "index"), _curl(f, "middle", "ring", "pinky"))


def classify(f, cfg, previous=Gesture.NONE):
    """Return (gesture, confidence). The first match in priority order wins."""
    ordered = (
        (Gesture.PINCH, lambda: pinch(f, cfg, previous == Gesture.PINCH)),
        (Gesture.RIGHT_PINCH, lambda: right_pinch(f, cfg, previous == Gesture.RIGHT_PINCH)),
        (Gesture.THUMB_UP, lambda: thumb_up(f)),
        (Gesture.THUMB_DOWN, lambda: thumb_down(f)),
        (Gesture.FIST, lambda: fist(f)),
        (Gesture.OPEN_PALM, lambda: open_palm(f)),
        (Gesture.SCROLL, lambda: scroll(f)),
        (Gesture.POINT, lambda: point(f)),
    )
    for gesture, check in ordered:
        score = check()
        if score > 0:
            return gesture, score
    return Gesture.NONE, 0.0
