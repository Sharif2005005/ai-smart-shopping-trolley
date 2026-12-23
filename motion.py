"""FROM-SCRATCH STEP: background subtraction, written with NumPy only.

It answers one question: is something moving inside the box?
"""
import numpy as np

import config


def dilate(mask):
    """A pixel becomes white if ANY pixel in its 3x3 neighbourhood is white."""
    h, w = mask.shape
    padded = np.pad(mask, 1)                      # add a black border
    result = np.zeros_like(mask)
    for dy in range(3):
        for dx in range(3):
            result |= padded[dy:dy + h, dx:dx + w]
    return result


def erode(mask):
    """A pixel stays white only if ALL pixels in its 3x3 neighbourhood are white."""
    h, w = mask.shape
    padded = np.pad(mask, 1)
    result = np.ones_like(mask)
    for dy in range(3):
        for dx in range(3):
            result &= padded[dy:dy + h, dx:dx + w]
    return result


def changed_pixels(gray, background):
    """White where the image differs from the background, without the noise."""
    difference = np.abs(gray - background)
    mask = difference > config.THRESHOLD
    return dilate(erode(mask))                    # opening


def to_gray(image):
    """Average the 3 colours. Every 2nd pixel is enough, and 4x faster."""
    return image[::2, ::2].astype(np.float32).mean(axis=2)


class MotionDetector:
    def __init__(self):
        self.background = None

    def update(self, image):
        """Returns (mask, moving) for the newest image of the box."""
        gray = to_gray(image)
        if self.background is None or self.background.shape != gray.shape:
            self.background = gray                # first image = first background

        mask = changed_pixels(gray, self.background)
        moving = mask.mean() > config.MOVING_PIXELS

        # new background = a * frame + (1 - a) * old background
        a = config.ALPHA
        self.background = a * gray + (1 - a) * self.background
        return mask, moving
