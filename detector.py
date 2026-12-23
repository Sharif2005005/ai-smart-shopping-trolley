"""YOLO says WHAT each product is and WHERE it is. ByteTrack gives each one an ID."""
import os
from dataclasses import dataclass

from ultralytics import YOLO

import config


@dataclass
class Product:
    name: str
    confidence: float
    corners: tuple        # x1, y1, x2, y2
    id: int               # same product = same ID in the next frame (None = no ID yet)

    @property
    def centre(self):
        x1, y1, x2, y2 = self.corners
        return (x1 + x2) / 2, (y1 + y2) / 2


class Detector:
    def __init__(self, names):
        trained = os.path.exists(config.TRAINED_MODEL)
        self.model = YOLO(config.TRAINED_MODEL if trained else config.STARTER_MODEL)
        # Only look for the products in prices.csv
        self.classes = [i for i, name in self.model.names.items() if name in names]
        if not self.classes:
            raise SystemExit("None of the names in prices.csv are known by the YOLO model.")

    def find(self, frame):
        result = self.model.track(
            frame, persist=True, tracker="bytetrack.yaml", conf=config.CONFIDENCE,
            classes=self.classes, agnostic_nms=True, verbose=False)[0]
        products = []
        for box in result.boxes:
            products.append(Product(
                name=self.model.names[int(box.cls)],
                confidence=float(box.conf),
                corners=tuple(int(v) for v in box.xyxy[0]),
                id=None if box.id is None else int(box.id)))
        return products
