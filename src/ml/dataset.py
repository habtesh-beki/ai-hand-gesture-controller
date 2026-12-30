"""Sample files and landmark normalisation shared by collection, training and runtime."""
import csv

import numpy as np

from ..gesture_recognition import features

HEADER = ["label", "recording", "hand"] + [f"{a}{i}" for i in range(21) for a in "xyz"]


def normalize(world, hand_label):
    """Wrist at origin, palm size 1, left hands mirrored. Orientation is kept on
    purpose: thumb up and thumb down differ only by it."""
    p = np.asarray(world, dtype=np.float64).reshape(21, 3).copy()
    p -= p[0]
    p /= features.palm_size(p)
    if hand_label == "Left":
        p[:, 0] *= -1
    return p


def vector(world, hand_label):
    p = normalize(world, hand_label)
    f = features.extract(p)
    extra = [*f.extended.values(), *f.reach.values(), f.thumb_out, f.thumb_up,
             f.thumb_clear, f.pinch, f.right_pinch]
    return np.concatenate([p[1:].ravel(), extra])


def append(path, rows):
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        writer = csv.writer(fh)
        if new:
            writer.writerow(HEADER)
        writer.writerows(rows)


def load(directory):
    X, y, groups = [], [], []
    seen = set()
    for path in sorted(directory.glob("*.csv")):
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                world = np.array([float(row[k]) for k in HEADER[3:]]).reshape(21, 3)
                key = (row["label"], tuple(np.round(world, 4).ravel()))
                if key in seen:  # exact duplicates would leak between folds
                    continue
                seen.add(key)
                X.append(vector(world, row["hand"]))
                y.append(row["label"])
                groups.append(row["recording"])
    return np.array(X), np.array(y), np.array(groups)
