from enum import Enum


class Gesture(str, Enum):
    NONE = "none"
    POINT = "point"
    PINCH = "pinch"
    RIGHT_PINCH = "right_pinch"
    SCROLL = "scroll"
    OPEN_PALM = "open_palm"
    FIST = "fist"
    THUMB_UP = "thumb_up"
    THUMB_DOWN = "thumb_down"


LABELS = {
    Gesture.NONE: "Neutral", Gesture.POINT: "Point", Gesture.PINCH: "Pinch",
    Gesture.RIGHT_PINCH: "Middle Pinch", Gesture.SCROLL: "Two Fingers",
    Gesture.OPEN_PALM: "Open Palm", Gesture.FIST: "Fist",
    Gesture.THUMB_UP: "Thumb Up", Gesture.THUMB_DOWN: "Thumb Down",
}
