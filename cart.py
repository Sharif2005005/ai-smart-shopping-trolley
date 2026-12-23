"""Decides when a product was really added or removed, and keeps the bill.

The cart remembers each product on the bill: its name, WHERE it lies (its box) and
WHAT that spot looked like (a small grey picture). When the box has been still for a
moment, it compares this memory with what YOLO sees now."""
import csv
from collections import Counter

import cv2
import numpy as np

import config


def load_prices(path="prices.csv"):
    with open(path, newline="", encoding="utf-8-sig") as file:
        return {row["name"].strip(): float(row["price"]) for row in csv.DictReader(file)}


def area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def common_area(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def overlap(a, b):
    """Intersection over union: 0 = boxes apart, 1 = the same box."""
    common = common_area(a, b)
    return common / (area(a) + area(b) - common + 1e-9)


def covered_part(box, cover):
    """How much of `box` lies under `cover` (0 = nothing, 1 = all of it)."""
    return common_area(box, cover) / (area(box) + 1e-9)


def cut(gray, box):
    x1, y1, x2, y2 = (max(0, int(v)) for v in box)
    return gray[y1:y2, x1:x2].copy()


class Item:
    """One product on the bill."""
    def __init__(self, name, corners, gray, others):
        self.name = name
        self.remember(corners, gray, others)

    def remember(self, corners, gray, others):
        self.corners = tuple(max(0, int(v)) for v in corners)
        self.picture = cut(gray, self.corners)              # what its spot looks like now
        self.free = self.not_under(others)                  # its pixels no other product lay on

    def not_under(self, others):
        """True for the pixels of its spot that none of the `others` boxes lies on."""
        free = np.ones(self.picture.shape, bool)
        x1, y1 = self.corners[:2]
        for p in others:
            ox1, oy1, ox2, oy2 = (int(v) for v in p.corners)
            free[max(oy1 - y1, 0):max(oy2 - y1, 0), max(ox1 - x1, 0):max(ox2 - x1, 0)] = False
        return free

    def check_spot(self, gray, others):
        """Compares its spot with the picture we remembered (camera brightness is locked).
        Returns "same", "changed" or "covered" (less than half of it can be seen)."""
        difference = np.abs(cut(gray, self.corners).astype(int) - self.picture.astype(int))
        if difference.mean() < config.SAME_PICTURE:
            return "same"
        free_now = self.not_under(others)
        if free_now.mean() < 1 - config.HIDDEN:
            return "covered"
        visible = self.free & free_now                      # not under a product then or now
        if not visible.any():
            visible = free_now
        return "same" if difference[visible].mean() < config.SAME_PICTURE else "changed"


class Cart:
    def __init__(self, prices):
        self.prices = prices
        self.empty_box = None       # grey picture of the empty box (set by the app)
        self.clear()

    def clear(self):
        self.items = []             # one Item per product on the bill
        self.start_waiting()

    def set_empty_box(self, gray_box, area):
        """Remember what the EMPTY box looks like (grey picture of the box area)."""
        self.empty_box, self.area = gray_box, area

    def start_waiting(self):
        self.still_since = None
        self.frames = []            # the products YOLO saw, one list per frame
        self.checked = False

    def count(self):
        return Counter(item.name for item in self.items)    # e.g. {"mars": 2}

    def total(self):
        return sum(self.prices[item.name] for item in self.items)

    def update(self, products, moving, now, frame):
        """Call once per frame with the products inside the box.
        Returns messages such as "+1 mars"."""
        if moving:                  # a hand is in the box: wait, do not touch the bill
            self.start_waiting()
            return []
        if self.still_since is None:
            self.still_since = now
        self.frames.append(products)

        still_long_enough = now - self.still_since >= config.STILL_SECONDS
        if self.checked or not still_long_enough or len(self.frames) < config.MIN_FRAMES:
            return []

        self.checked = True         # check once, then wait for the next movement
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return self.compare_with_bill(self.steady_products(), gray)

    def steady_products(self):
        """The frame with the most products, keeping only the products YOLO saw
        in at least half of the frames (so one wrong frame changes nothing)."""
        best = max(self.frames, key=len)

        def seen_in(frame, p):
            return any(q.name == p.name and overlap(q.corners, p.corners) > 0.5 for q in frame)

        return [p for p in best if 2 * sum(seen_in(f, p) for f in self.frames) >= len(self.frames)]

    def box_is_empty(self, gray):
        """Does the box look like our picture of the EMPTY box? (False if we have none)"""
        if self.empty_box is None:
            return False
        x1, y1, x2, y2 = self.area
        changed = np.abs(gray[y1:y2, x1:x2].astype(int) - self.empty_box.astype(int)) > config.THRESHOLD
        return changed.mean() < config.EMPTY_CHANGE

    def compare_with_bill(self, products, gray):
        # 0. The box looks exactly like the empty box: everything was taken out
        if self.box_is_empty(gray):
            messages = [f"-1 {item.name}" for item in self.items]
            self.items = []
            return messages + ["The box is empty"] if messages else []

        messages = []
        new = list(products)        # products that are not on the bill (yet)

        # 1. Same name at about the same place = the same product (it may have moved a bit)
        found = {}                  # item on the bill -> the product YOLO sees for it now
        for item in self.items:
            match = next((p for p in new if p.name == item.name
                          and overlap(p.corners, item.corners) > config.SAME_PLACE), None)
            if match:
                new.remove(match)
                found[item] = match

        def on_top_of(item):
            """The products that may lie ON this item: only products put in AFTER it.
            A product that was in the box before it cannot be on top of it:
            we saw this item lying over it."""
            later = self.items[self.items.index(item) + 1:]
            return [found[i] for i in later if i in found] + new

        for item, p in found.items():
            item.remember(p.corners, gray, on_top_of(item))

        # 2. A product on the bill that YOLO did not find this time
        for item in [i for i in self.items if i not in found]:
            on_top = on_top_of(item)
            spot = item.check_spot(gray, on_top)
            if spot == "same":
                # The part we can see looks the same: it lies there, YOLO missed it or gave
                # it a wrong name. A "new" product on the same spot is that wrong name.
                new = [p for p in new if overlap(p.corners, item.corners) <= config.SAME_PLACE]
            elif spot == "covered":
                cover = max(on_top, key=lambda p: covered_part(item.corners, p.corners))
                messages.append(f"{item.name} is under {cover.name}, kept on the bill")
            else:
                self.items.remove(item)             # the part we can see changed = taken out
                messages.append(f"-1 {item.name}")

        # 3. What is left is really new
        for p in new:
            self.items.append(Item(p.name, p.corners, gray, [q for q in new if q is not p]))
            messages.append(f"+1 {p.name}")
        return messages
