import cv2
import numpy as np
import pytest

from flashbeta.gym.detector import Detection

GREY_WALL = (200, 200, 200)
RED = (0, 0, 220)
BLUE = (200, 80, 20)
BLACK = (30, 30, 30)


@pytest.fixture
def gym_wall():
    """A grey wall with two red holds, one blue hold and a black volume, and their boxes."""
    image = np.full((300, 300, 3), GREY_WALL, dtype=np.uint8)
    cv2.circle(image, (60, 60), 15, RED, -1)
    cv2.circle(image, (200, 220), 15, RED, -1)
    cv2.circle(image, (150, 100), 15, BLUE, -1)
    cv2.rectangle(image, (235, 25), (285, 75), BLACK, -1)
    detections = [
        Detection((40, 40, 80, 80), 0.9, volume=False),
        Detection((180, 200, 220, 240), 0.8, volume=False),
        Detection((130, 80, 170, 120), 0.85, volume=False),
        Detection((230, 20, 290, 80), 0.7, volume=True),
    ]
    return image, detections
