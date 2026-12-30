"""Geometric description of a hand: joint angles and palm-normalised distances."""
from dataclasses import dataclass

import numpy as np

FINGERS = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
           "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}


def angle(a, b, c):
    """Angle at b in degrees (180 = straight)."""
    u, v = a - b, c - b
    cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def ramp(value, low, high):
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


@dataclass
class Features:
    extended: dict       # finger name -> 0 (curled) .. 1 (straight)
    reach: dict          # finger name -> tip distance from palm centre, palm lengths
    thumb_out: float     # 0..1, thumb straight and away from the palm
    thumb_up: float      # +1 thumb points up, -1 down (image axes)
    thumb_clear: float   # how far the thumb tip is above(+)/below(-) the knuckles
    pinch: float         # thumb tip to index tip, palm lengths
    right_pinch: float   # thumb tip to middle tip, palm lengths


def palm_size(points):
    return float(max(np.linalg.norm(points[9] - points[0]),
                     np.linalg.norm(points[17] - points[5])) + 1e-9)


def extract(world):
    """world: (21, 3) with x right, y down (MediaPipe world landmarks)."""
    p = np.asarray(world, dtype=np.float64)
    size = palm_size(p)
    centre = p[[0, 5, 9, 13, 17]].mean(axis=0)

    def dist(a, b):
        return float(np.linalg.norm(a - b) / size)

    extended, reach = {}, {}
    for name, (mcp, pip, dip, tip) in FINGERS.items():
        bend = (angle(p[mcp], p[pip], p[dip]) + angle(p[pip], p[dip], p[tip])) / 2
        base = angle(p[0], p[mcp], p[pip])  # folding at the knuckle
        extended[name] = min(ramp(bend, 130, 165), ramp(base, 105, 145))
        reach[name] = dist(p[tip], centre)

    straight = ramp((angle(p[1], p[2], p[3]) + angle(p[2], p[3], p[4])) / 2, 135, 165)
    thumb_out = min(straight, ramp(dist(p[4], p[5]), 0.40, 0.75))

    direction = p[4] - p[2]
    direction = direction / (np.linalg.norm(direction) + 1e-9)
    up = float(-direction[1])
    knuckle_y = p[[5, 9, 13, 17], 1]
    if up >= 0:
        clear = float((knuckle_y.min() - p[4, 1]) / size)
    else:
        clear = float((knuckle_y.max() - p[4, 1]) / size)

    return Features(extended, reach, thumb_out, up, clear,
                    dist(p[4], p[8]), dist(p[4], p[12]))
