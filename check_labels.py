"""Check and fix the box of every photo by hand.   Run:  python check_labels.py

Each photo is shown with its box (green).
  ENTER or SPACE = the box is good, next photo
  drag the mouse = draw a new box around the product (then press ENTER)
  D              = delete this photo (blurry, hand in it, product cut off)
  A              = go back one photo
  ESC            = stop. Your work is saved; next time it starts where you stopped.
"""
import glob
import os

import cv2

DONE_FILE = "dataset/checked.txt"     # names of the photos already checked
WINDOW = "Check labels"


def read_box(label_file, w, h):
    """YOLO label (class, centre x, centre y, width, height, all 0 to 1) to corners in pixels."""
    c, x, y, bw, bh = open(label_file).read().split()
    x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
    return int(c), [int(x - bw / 2), int(y - bh / 2), int(x + bw / 2), int(y + bh / 2)]


def write_box(label_file, c, box, w, h):
    x1, y1, x2, y2 = box
    with open(label_file, "w") as out:
        out.write(f"{c} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}\n")


def main():
    photos = sorted(glob.glob("dataset/images/*/*.jpg"))
    done = set(open(DONE_FILE).read().split("\n")) if os.path.exists(DONE_FILE) else set()
    i = next((k for k, p in enumerate(photos) if p not in done), len(photos))
    drag = {}

    def mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            drag["start"], drag["now"] = (x, y), (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and "start" in drag:
            drag["now"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and "start" in drag:
            (ax, ay), drag["now"] = drag.pop("start"), None
            if abs(x - ax) > 5 and abs(y - ay) > 5:
                drag["new"] = [min(ax, x), min(ay, y), max(ax, x), max(ay, y)]

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, mouse)

    while 0 <= i < len(photos):
        photo = photos[i]
        label = photo.replace("images", "labels")[:-4] + ".txt"
        image = cv2.imread(photo)
        h, w = image.shape[:2]
        c, box = read_box(label, w, h)
        drag.clear()

        while True:
            if "new" in drag:
                box = drag["new"]
            view = image.copy()
            cv2.rectangle(view, box[:2], box[2:], (0, 255, 0), 2)
            if drag.get("start") and drag.get("now"):
                cv2.rectangle(view, drag["start"], drag["now"], (0, 255, 255), 1)
            name = os.path.basename(photo).rsplit("_", 1)[0]
            cv2.putText(view, f"{i + 1}/{len(photos)}  {name}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(view, "ENTER ok   drag = new box   D delete   A back   ESC stop", (10, h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(20) & 0xFF
            if ord("A") <= key <= ord("Z"):          # Caps Lock on
                key += 32
            if key in (13, 32):                      # ENTER or SPACE: keep this box
                write_box(label, c, box, w, h)
                done.add(photo)
                i += 1
                break
            if key == ord("d"):                      # delete the photo and its label
                os.remove(photo)
                os.remove(label)
                done.discard(photo)
                photos.pop(i)
                break
            if key == ord("a"):
                i = max(0, i - 1)
                break
            if key == 27:
                i = -1
                break
        with open(DONE_FILE, "w") as out:
            out.write("\n".join(sorted(done)))

    cv2.destroyAllWindows()
    print(f"Checked {len(done)} of {len(photos)} photos.")


if __name__ == "__main__":
    main()
