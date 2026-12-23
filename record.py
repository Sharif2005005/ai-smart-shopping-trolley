"""Takes product photos and labels them automatically.   Run:  python record.py

Put ONE product in the picture, take your hand away, press SPACE.
Turn or move the product and press SPACE again.

First drag the mouse around the box (only the inside of the box is used).
Keys:  B = save the empty background    SPACE = take photo    N = next product    ESC = quit
"""
import json
import os
import time

import cv2
import numpy as np

import config
from cart import load_prices
from motion import changed_pixels, to_gray

BOX_FILE = "box.json"       # where the box is in the picture (shared with app.py)


def find_product(frame, background):
    """Returns x1, y1, x2, y2 around whatever is different from the empty background."""
    mask = changed_pixels(to_gray(frame), background)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    parts = stats[1:]                                  # part 0 is the background
    if count < 2 or parts[:, cv2.CC_STAT_AREA].max() < 100:
        return None
    parts = parts[parts[:, cv2.CC_STAT_AREA] > 0.1 * parts[:, cv2.CC_STAT_AREA].max()]
    x1, y1 = parts[:, 0].min(), parts[:, 1].min()
    x2, y2 = (parts[:, 0] + parts[:, 2]).max(), (parts[:, 1] + parts[:, 3]).max()
    return int(x1) * 2, int(y1) * 2, int(x2) * 2, int(y2) * 2   # to_gray halves the size


def save(frame, corners, class_number, name, folder):
    """Saves the photo and its YOLO label: class, centre x, centre y, width, height (0 to 1)."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = corners
    label = f"{class_number} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}\n"
    file = f"{name}_{int(time.time() * 1000)}"
    os.makedirs(f"dataset/images/{folder}", exist_ok=True)
    os.makedirs(f"dataset/labels/{folder}", exist_ok=True)
    cv2.imwrite(f"dataset/images/{folder}/{file}.jpg", frame)
    with open(f"dataset/labels/{folder}/{file}.txt", "w") as out:
        out.write(label)


def main():
    names = list(load_prices())
    test = input("Are these the final TEST photos? (y/n) ").strip().lower() == "y"
    camera = cv2.VideoCapture(config.CAMERA, cv2.CAP_DSHOW)
    config.lock_camera(camera)
    background, number, taken = None, 0, 0

    # We only look INSIDE the box. Drag the mouse around the box to mark it.
    # It is saved to box.json, the same file app.py uses.
    area = tuple(json.load(open(BOX_FILE))) if os.path.exists(BOX_FILE) else None
    drag = {}

    def mouse(event, x, y, flags, param):
        nonlocal area, background
        if event == cv2.EVENT_LBUTTONDOWN:
            drag["start"] = x, y
        if event == cv2.EVENT_LBUTTONUP and "start" in drag:
            (ax, ay) = drag.pop("start")
            x1, x2 = sorted((ax, x))
            y1, y2 = sorted((ay, y))
            if x2 - x1 > 50 and y2 - y1 > 50:
                area, background = (x1, y1, x2, y2), None    # new area: press B again
                with open(BOX_FILE, "w") as file:
                    json.dump(area, file)

    cv2.namedWindow("Record products")
    cv2.setMouseCallback("Record products", mouse)

    while True:
        ok, frame = camera.read()
        if not ok:
            raise SystemExit("No picture. Is the webcam connected?")
        corners = None
        if area and background is not None:
            x1, y1, x2, y2 = area
            found = find_product(frame[y1:y2, x1:x2], background)
            if found:                                   # back to whole-picture coordinates
                corners = (found[0] + x1, found[1] + y1, found[2] + x1, found[3] + y1)

        # A product box covering almost the whole marked area means the background is
        # out of date (box moved, light changed, a hand is in). Such a photo is NOT saved.
        bad = corners is not None and (corners[2] - corners[0]) * (corners[3] - corners[1]) > \
            0.8 * (area[2] - area[0]) * (area[3] - area[1])

        view = frame.copy()
        if area:
            cv2.rectangle(view, area[:2], area[2:], (255, 0, 0), 1)
        if corners:
            cv2.rectangle(view, corners[:2], corners[2:], (0, 0, 255) if bad else (0, 200, 0), 2)
        if area is None:
            text = "Drag the mouse around the box"
        elif background is None:
            text = "Empty the box, then press B"
        else:
            text = f"{names[number]}: {taken} photos"
        if bad:
            text = "BOX TOO BIG: take product out, press B again"
        cv2.putText(view, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.imshow("Record products", view)

        key = cv2.waitKey(1) & 0xFF
        if ord("A") <= key <= ord("Z"):     # Caps Lock on: treat B like b
            key += 32
        if key == 27:
            break
        if key == ord("b") and area:
            x1, y1, x2, y2 = area
            background = to_gray(frame[y1:y2, x1:x2])   # the empty box only
        if key == ord("n"):
            number, taken = (number + 1) % len(names), 0
        if key == ord(" ") and corners and not bad:
            taken += 1
            # every 5th photo is for validation, unless this is the test session
            folder = "test" if test else "val" if taken % 5 == 0 else "train"
            save(frame, corners, number, names[number], folder)


if __name__ == "__main__":
    main()
