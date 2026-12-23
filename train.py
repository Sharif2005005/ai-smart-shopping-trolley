"""Teaches YOLO our products.   Run:  python train.py

Important: do not change the ORDER of the products in prices.csv after taking photos.
"""
import json
import os
import shutil

from ultralytics import YOLO

import config
from cart import load_prices


def main(epochs=150):
    data = {"path": os.path.abspath("dataset"), "train": "images/train", "val": "images/val",
            "names": list(load_prices())}
    if os.path.exists("dataset/images/test"):
        data["test"] = "images/test"
    with open("dataset/data.yaml", "w") as file:
        json.dump(data, file)           # JSON is also valid YAML

    model = YOLO(config.STARTER_MODEL)              # start from the pretrained model
    # patience: stop early if 40 rounds bring no improvement
    # degrees: each training photo is also tilted randomly by up to 10 degrees
    # hsv_v: each training photo is made randomly up to 60% darker or brighter
    # (default 40%), because the light in the room and the camera setting change
    model.train(data="dataset/data.yaml", epochs=epochs, patience=40, imgsz=640, workers=2,
                hsv_v=0.6, degrees=10,
                project=os.path.abspath("results"), name="train")
    os.makedirs("models", exist_ok=True)
    shutil.copy(model.trainer.best, config.TRAINED_MODEL)

    if "test" in data:                              # honest score on photos it never saw
        YOLO(config.TRAINED_MODEL).val(data="dataset/data.yaml", split="test", workers=4,
                                       project=os.path.abspath("results"), name="test")


if __name__ == "__main__":
    main()
