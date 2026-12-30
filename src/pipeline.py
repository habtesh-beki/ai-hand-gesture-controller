"""Hand -> what the controller needs to know about it."""
from dataclasses import dataclass

from .gesture_recognition import features, rules
from .gesture_recognition.gestures import Gesture
from .hand_tracking.tracker import INDEX_MCP, INDEX_TIP, MIDDLE_MCP, WRIST


@dataclass
class Observation:
    raw: Gesture
    confidence: float
    tip: tuple      # index fingertip, normalised camera coordinates
    palm: tuple     # palm centre
    closing: bool   # fingers approaching a pinch: hold the cursor still
    pinch: float
    right_pinch: float


def observe(hand, cfg, previous, classifier=None):
    f = features.extract(hand.world)
    if classifier is None:
        raw, confidence = rules.classify(f, cfg.gestures, previous)
    else:
        raw, confidence = classifier.predict(hand.world, hand.label)
    freeze = cfg.gestures.pinch_freeze
    closing = ((f.pinch < freeze and f.reach["index"] >= rules.MIN_REACH) or
               (f.right_pinch < freeze and f.extended["ring"] >= 0.5
                and f.reach["middle"] >= rules.MIN_REACH))
    palm = hand.image[[WRIST, INDEX_MCP, MIDDLE_MCP], :2].mean(axis=0)
    return Observation(raw, confidence, tuple(map(float, hand.image[INDEX_TIP, :2])),
                       (float(palm[0]), float(palm[1])), closing, f.pinch, f.right_pinch)
