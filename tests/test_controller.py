from copy import deepcopy

import pytest

from src.config import load_config
from src.controller import Controller
from src.gesture_recognition.gestures import Gesture as G
from src.mouse_control.backends import FailSafe
from src.mouse_control.mapping import ScreenMapper
from src.pipeline import Observation


class Mouse:
    screen = (1920, 1080)

    def __init__(self):
        self.log, self.fail = [], False

    def position(self):
        return (960, 540)

    def move(self, x, y):
        if self.fail:
            raise FailSafe()
        self.log.append(("move", x, y))

    def down(self, button="left"):
        self.log.append(("down", button))

    def up(self, button="left"):
        self.log.append(("up", button))

    def scroll(self, n):
        self.log.append(("scroll", n))

    def close(self):
        pass

    def count(self, kind):
        return sum(1 for e in self.log if e[0] == kind)


class Vol:
    def __init__(self):
        self.calls, self.level = [], 0.5

    def change(self, d):
        self.calls.append(d)
        return self.level


@pytest.fixture
def rig():
    cfg = deepcopy(load_config())
    cfg.control["start_paused"] = False
    mouse, vol = Mouse(), Vol()
    mapper = ScreenMapper(mouse.screen, cfg.cursor.region)
    return Controller(cfg, mouse, vol, mapper), mouse, vol


def feed(c, gesture, start, seconds, palm=(0.5, 0.5), dy=0.0):
    t, i = start, 0
    while t < start + seconds:
        if gesture is None:
            c.update(None, t)
        else:
            p = (palm[0], palm[1] + dy * i)
            c.update(Observation(gesture, 1.0, (0.5, 0.45), p, False, 1.0, 1.0), t)
        t, i = t + 1 / 30, i + 1
    return t


def test_paused_does_nothing(rig):
    c, mouse, vol = rig
    c.set_paused(True)
    t = 0
    for g in G:
        if g != G.OPEN_PALM:
            t = feed(c, g, t, 1.0)
    assert mouse.log == [] and vol.calls == []


def test_one_click_per_pinch(rig):
    c, mouse, _ = rig
    t = feed(c, G.PINCH, 0, 2.0)
    assert mouse.count("down") == 1 == mouse.count("up")
    t = feed(c, G.NONE, t, 0.6)
    feed(c, G.PINCH, t, 0.3)
    assert mouse.count("down") == 2


def test_right_click(rig):
    c, mouse, _ = rig
    feed(c, G.RIGHT_PINCH, 0, 0.5)
    assert ("down", "right") in mouse.log and ("down", "left") not in mouse.log


def test_click_cooldown(rig):
    c, mouse, _ = rig
    t = 0
    for _ in range(2):  # second pinch arrives inside the cooldown
        t = feed(c, G.PINCH, t, 0.14)
        t = feed(c, G.NONE, t, 0.14)
    assert mouse.count("down") == 1


def test_drag_moves_and_releases_when_hand_is_lost(rig):
    c, mouse, _ = rig
    t = feed(c, G.FIST, 0, 0.6)
    assert c.dragging and mouse.count("down") == 1
    t = feed(c, None, t, 0.15)  # short dropout: still holding
    assert c.dragging
    feed(c, None, t, 0.3)
    assert not c.dragging and mouse.count("up") == 1


def test_pause_releases_drag(rig):
    c, mouse, _ = rig
    feed(c, G.FIST, 0, 0.6)
    c.toggle_pause()
    assert not c.dragging and mouse.count("up") == 1


def test_brief_fist_does_not_drag(rig):
    c, mouse, _ = rig
    feed(c, G.FIST, 0, 0.2)
    assert mouse.count("down") == 0


def test_volume_is_rate_limited(rig):
    c, _, vol = rig
    feed(c, G.THUMB_UP, 0, 1.9)  # fires at 0.4, 1.0, 1.6
    assert vol.calls == [1, 1, 1]


def test_thumb_down(rig):
    c, _, vol = rig
    feed(c, G.THUMB_DOWN, 0, 0.5)
    assert vol.calls == [-1]


@pytest.mark.parametrize("dy,sign", [(-0.01, 1), (0.01, -1)])
def test_scroll_direction(rig, dy, sign):
    c, mouse, _ = rig
    feed(c, G.SCROLL, 0, 1.0, dy=dy)
    steps = [e[1] for e in mouse.log if e[0] == "scroll"]
    assert steps and all(s * sign > 0 for s in steps)


def test_open_palm_hold_toggles_once(rig):
    c, mouse, _ = rig
    t = feed(c, G.OPEN_PALM, 0, 5.0)
    assert c.paused and mouse.log == []
    t = feed(c, G.NONE, t, 0.5)
    feed(c, G.OPEN_PALM, t, 2.5)
    assert not c.paused


def test_failsafe_pauses(rig):
    c, mouse, _ = rig
    mouse.fail = True
    feed(c, G.POINT, 0, 0.5)
    assert c.paused and c.action.startswith("FAILSAFE")
