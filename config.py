"""All the numbers we may need to change are here."""
import cv2

CAMERA = 1                # 0 = first webcam, 1 = second webcam
EXPOSURE = -4             # FIXED brightness. Auto brightness changes the whole picture when a
                          # product goes in, which breaks background subtraction.
                          # Each step = 2x longer: -4 = 1/16 s (16 pictures/s), -2 = 1/4 s (only 4/s,
                          # blurry and washed out). Too dark: -3. Too bright: -5. None = automatic.
TRAINED_MODEL = "models/best.pt"   # our own model (made by train.py)
STARTER_MODEL = "yolo11n.pt"       # pretrained model, used until ours exists
CONFIDENCE = 0.6          # ignore detections that YOLO is less sure about
                          # (v7: every right product scores 0.77+, one ghost box scored 0.56)

# Background subtraction
THRESHOLD = 25            # a pixel "changed" if it differs by more than this (0-255)
ALPHA = 0.1               # how fast the background learns (0 = never, 1 = instantly)
MOVING_PIXELS = 0.01      # "moving" if more than 1% of the box area changed

# Cart
STILL_SECONDS = 1.0       # how long the box must be still before we count
MIN_FRAMES = 5            # count over at least this many frames
SAME_PLACE = 0.3          # boxes overlapping more than this (IoU) = the same spot
SAME_PICTURE = 20         # a spot "looks the same" if its pixels differ by less than this
                          # on average (0-255). Another product or the empty floor: 36+
HIDDEN = 0.5              # a product is "under" another if more than half of it is covered
EMPTY_CHANGE = 0.01       # box "looks empty" if under 1% of its pixels differ from the empty-box picture
SAVE_CHECKS = True        # save a picture + log line of every bill check in checks/ (to find mistakes)


def lock_camera(camera):
    """Turns off automatic brightness and colour, so the empty box always looks the same."""
    if EXPOSURE is not None:
        camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)   # 0.25 = manual (DirectShow)
        camera.set(cv2.CAP_PROP_EXPOSURE, EXPOSURE)
        camera.set(cv2.CAP_PROP_AUTO_WB, 0)
