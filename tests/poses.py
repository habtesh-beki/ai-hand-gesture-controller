"""Constructed 21-point hands for unit tests (never used by the application)."""
import numpy as np

MCP_X = {"index": -0.35, "middle": -0.1, "ring": 0.12, "pinky": 0.33}
BASE = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}


def hand(up=(), thumb="in"):
    p = np.zeros((21, 3))
    for name, x in MCP_X.items():
        i = BASE[name]
        if name in up:
            p[i:i + 4] = [(x, -1, 0), (x, -1.4, 0), (x, -1.7, 0), (x, -1.95, 0)]
        else:
            p[i:i + 4] = [(x, -1, 0), (x, -1.25, -0.3), (x, -1.0, -0.45), (x, -0.8, -0.3)]
    p[1] = (-0.35, -0.25, 0)
    p[2:5] = {"in": [(-0.5, -0.6, 0), (-0.3, -0.85, -0.3), (-0.1, -0.8, -0.45)],
              "out": [(-0.65, -0.5, 0), (-0.85, -0.75, 0), (-1.0, -1.0, 0)],
              "side": [(-0.65, -0.55, 0), (-0.95, -0.6, 0), (-1.2, -0.65, 0)]}[thumb]
    return p


def thumbs(up=True):
    p = hand((), "side")
    x, y = p[:, 0].copy(), p[:, 1].copy()
    p[:, 0], p[:, 1] = (-y, x) if up else (y, -x)
    return p


def pinch():
    p = hand(("middle", "ring", "pinky"))
    p[5:9] = [(-0.35, -1, 0), (-0.5, -1.3, 0), (-0.65, -1.4, -0.1), (-0.75, -1.35, -0.15)]
    p[2:5] = [(-0.65, -0.55, 0), (-0.75, -0.95, -0.1), (-0.75, -1.3, -0.15)]
    return p


def right_pinch():
    p = hand(("index", "ring", "pinky"))
    p[9:13] = [(-0.1, -1, 0), (-0.15, -1.35, -0.15), (-0.3, -1.45, -0.25), (-0.4, -1.4, -0.3)]
    p[2:5] = [(-0.55, -0.6, 0), (-0.55, -1.0, -0.2), (-0.42, -1.37, -0.3)]
    return p
