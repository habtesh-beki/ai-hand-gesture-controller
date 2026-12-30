import joblib

from ..gesture_recognition.gestures import Gesture
from . import dataset


class MLClassifier:
    def __init__(self, model_path, threshold):
        # joblib uses pickle: only load models you trained yourself.
        self.model = joblib.load(model_path)["model"]
        self.threshold = threshold

    def predict(self, world, hand_label):
        proba = self.model.predict_proba([dataset.vector(world, hand_label)])[0]
        best = int(proba.argmax())
        if proba[best] < self.threshold:
            return Gesture.NONE, float(proba[best])
        return Gesture(self.model.classes_[best]), float(proba[best])


def load_classifier(cfg, model_path):
    """None means rule-based mode."""
    if cfg.gestures.classifier != "ml":
        return None
    try:
        return MLClassifier(model_path, cfg.gestures.confidence_threshold)
    except (OSError, KeyError, ValueError) as exc:
        print(f"ML model unavailable ({exc}); using rules")
        return None
