"""DATA AUGMENTATION: makes extra training photos by turning each photo 90, 180 and 270 degrees.
Run:  python rotate_photos.py        (once, before train.py)

Why: almost all our photos show the products upright, so the model failed on
products lying sideways. A photo turned 90 degrees shows the same product sideways.

Only TRAINING photos are turned. Validation and test photos stay real photos,
so their scores stay honest. Running it twice does nothing new.

The label moves with the photo. YOLO labels are 0 to 1 (centre x, centre y, width, height):
  turned right (clockwise):      new centre = (1 - y, x)   width and height swap
  turned left (anti-clockwise):  new centre = (y, 1 - x)   width and height swap
  turned upside down (180):      new centre = (1 - x, 1 - y)   width and height stay
"""
import glob
import os

import cv2

TURNS = {
    "r90": (cv2.ROTATE_90_CLOCKWISE, lambda x, y: (1 - y, x)),
    "r270": (cv2.ROTATE_90_COUNTERCLOCKWISE, lambda x, y: (y, 1 - x)),
    "r180": (cv2.ROTATE_180, lambda x, y: (1 - x, 1 - y)),
}


def main():
    made = 0
    for photo in sorted(glob.glob("dataset/images/train/*.jpg")):
        if photo.endswith(("r90.jpg", "r270.jpg", "r180.jpg")) or "multi" in photo:   # turned or several products
            continue
        label = photo.replace("images", "labels")[:-4] + ".txt"
        c, x, y, w, h = open(label).read().split()
        x, y, w, h = float(x), float(y), float(w), float(h)
        image = cv2.imread(photo)
        for tag, (turn, move) in TURNS.items():
            new_photo = photo[:-4] + tag + ".jpg"
            if os.path.exists(new_photo):
                continue
            nx, ny = move(x, y)
            nw, nh = (w, h) if tag == "r180" else (h, w)     # sideways: width and height swap
            cv2.imwrite(new_photo, cv2.rotate(image, turn))
            with open(new_photo.replace("images", "labels")[:-4] + ".txt", "w") as out:
                out.write(f"{c} {nx:.6f} {ny:.6f} {nw:.6f} {nh:.6f}\n")
            made += 1
    print(f"Made {made} turned photos.")


if __name__ == "__main__":
    main()
