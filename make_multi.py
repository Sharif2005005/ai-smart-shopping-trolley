"""DATA AUGMENTATION: makes training photos with 2 to 4 products in the box,
often lying right next to each other.
Run:  python make_multi.py        (once, before train.py)

Why: every photo we took has ONE product, so the model sometimes missed the
second product, mixed up two products that lay close together, or missed a small
product lying ON a big bag.

How ("copy-paste augmentation"):
  1. take a training photo with one product (photo A)
  2. take the product out of another training photo (photo B): only the pixels that
     differ from the box floor around it, so the floor of photo B is not copied
  3. turn it by 0, 90, 180 or 270 degrees, and paste it into photo A:
     ON TOP of a big product (a bar on a bag of chips), RIGHT NEXT TO a product that
     is already there (touching, or lying a little on its edge), or on any free spot
  4. the new label has all the boxes
Only TRAINING photos are used and made. Validation and test photos stay real.
"""
import glob
import json
import os
import random

import cv2
import numpy as np

HOW_MANY = 4000          # new photos to make
ON_TOP = 0.3             # share of products pasted on top of a big product (if there is one)
CLOSE = 0.7              # share of the others pasted right next to another product
MAX_SHARED = 0.15        # two boxes may share at most 15% of either box,
                         # except a small product lying on a product 3x bigger than it
MIN_COPIED = 0.45        # skip a cut-out if less than 45% of its box was copied: in dark photos
                         # the black Mars wrapper looks like the floor and only the letters are left
random.seed(1)


def read_label(photo):
    c, x, y, w, h = open(photo.replace("images", "labels")[:-4] + ".txt").read().split()[:5]
    return int(c), float(x), float(y), float(w), float(h)


def cut_out(image, corners):
    """The product's pixels and a mask: white where the product is, black for the floor."""
    x1, y1, x2, y2 = corners
    piece = image[y1:y2, x1:x2]
    border = np.concatenate([piece[:4].reshape(-1, 3), piece[-4:].reshape(-1, 3),
                             piece[:, :4].reshape(-1, 3), piece[:, -4:].reshape(-1, 3)])
    floor = np.median(border, axis=0)                           # colour of the floor around it
    mask = (np.abs(piece.astype(int) - floor).max(axis=2) > 30).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return piece, mask


def shared(a, b):
    """The biggest share of box a or box b that lies under the other box."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / smaller


def size(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def spot_on_top(box, pw, ph):
    """Top-left corner for a pw x ph product lying somewhere on `box`."""
    x1, y1, x2, y2 = box
    return random.randint(x1, max(x1, x2 - pw)), random.randint(y1, max(y1, y2 - ph))


def spot_next_to(box, pw, ph):
    """Top-left corner for a pw x ph product touching `box` on a random side.
    gap < 0 means it lies a little on the edge of the other product."""
    x1, y1, x2, y2 = box
    gap = random.randint(-12, 4)
    side = random.choice(["left", "right", "above", "below"])
    if side == "left":
        return x1 - gap - pw, random.randint(y1 - ph // 2, y2 - ph // 2)
    if side == "right":
        return x2 + gap, random.randint(y1 - ph // 2, y2 - ph // 2)
    if side == "above":
        return random.randint(x1 - pw // 2, x2 - pw // 2), y1 - gap - ph
    return random.randint(x1 - pw // 2, x2 - pw // 2), y2 + gap


def main():
    area = json.load(open("box.json"))                          # paste only inside the box
    photos = [p for p in glob.glob("dataset/images/train/*.jpg")
              if not p.endswith(("r90.jpg", "r270.jpg", "r180.jpg")) and "multi" not in p]
    by_product = {}                        # photos of each product, so every product is
    for p in photos:                       # chosen equally often (some have many more photos)
        by_product.setdefault(read_label(p)[0], []).append(p)
    products = list(by_product.values())
    made = 0
    while made < HOW_MANY:
        base = random.choice(random.choice(products))
        image = cv2.imread(base)
        h, w = image.shape[:2]
        c, x, y, bw, bh = read_label(base)
        boxes = [(c, [int((x - bw / 2) * w), int((y - bh / 2) * h), int((x + bw / 2) * w), int((y + bh / 2) * h)])]

        for _ in range(random.choice([1, 1, 2, 3])):             # add 1 to 3 more products
            other = random.choice(random.choice(products))
            oc, ox, oy, ow, oh = read_label(other)
            pw, ph = int(ow * w), int(oh * h)
            if pw < 10 or ph < 10 or ow * oh > 0.3:              # skip tiny boxes and huge bags
                continue
            corners = [int((ox - ow / 2) * w), int((oy - oh / 2) * h)]
            corners += [corners[0] + pw, corners[1] + ph]
            piece, mask = cut_out(cv2.imread(other), corners)
            if mask.mean() < MIN_COPIED:
                continue
            turn = random.choice([0, 1, 2, 3])                   # 0, 90, 180 or 270 degrees
            piece, mask = np.rot90(piece, turn).copy(), np.rot90(mask, turn).copy()
            ph, pw = mask.shape

            big = [b for _, b in boxes if size(b) >= 3 * pw * ph]
            for _ in range(40):                                  # find a free spot in the box
                if big and random.random() < ON_TOP:
                    px, py = spot_on_top(random.choice(big), pw, ph)
                elif random.random() < CLOSE:
                    px, py = spot_next_to(random.choice(boxes)[1], pw, ph)
                else:
                    px = random.randint(area[0], max(area[0], area[2] - pw))
                    py = random.randint(area[1], max(area[1], area[3] - ph))
                spot = [px, py, px + pw, py + ph]
                inside = area[0] <= px and area[1] <= py and spot[2] <= area[2] and spot[3] <= area[3]
                if inside and spot[2] < w and spot[3] < h and \
                        all(shared(spot, b) <= MAX_SHARED or size(b) >= 3 * size(spot) for _, b in boxes):
                    region = image[py:py + ph, px:px + pw]
                    region[mask > 0] = piece[mask > 0]          # paste the product pixels only
                    boxes.append((oc, spot))
                    break

        if len(boxes) < 2:
            continue
        name = os.path.basename(base)[:-4] + f"multi{made}"
        cv2.imwrite(f"dataset/images/train/{name}.jpg", image)
        with open(f"dataset/labels/train/{name}.txt", "w") as out:
            for c, (x1, y1, x2, y2) in boxes:
                out.write(f"{c} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}\n")
        made += 1
    print(f"Made {made} photos with several products.")


if __name__ == "__main__":
    main()
