# AI Smart Shopping Trolley

Real-time product detection and checkout. Course project for CMAI 480 Computer Vision, Qatar University, Fall 2026.

![Demo of the smart trolley](images/demo.gif)

A webcam above the trolley recognizes products and calculates the bill automatically, with no barcode scanning. When products are added, removed or partly covered, the bill updates once the scene is still.

## How it works

![System architecture](images/architecture.png)

1. **Motion detection:** written from scratch in NumPy with background subtraction, thresholding and morphological opening.
2. **Product detection and tracking:** a YOLO11n model fine-tuned on 11 products, with ByteTrack following each product between frames.
3. **Cart management:** box overlap (IoU) and appearance comparison decide what was added, removed or covered, then the total is calculated in Qatari riyals.

The training images were collected with the same camera setup. Rotation, brightness and copy-paste augmentation were used to improve recognition.

## Results

| Metric | Validation (480 images) | Test (110 images) |
|---|---|---|
| Precision | 99.5% | 100% |
| Recall | 99.8% | 100% |
| mAP50 | 99.7% | 100% |
| mAP50-95 | 96.6% | 75.3% |

These numbers measure product detection, not the accuracy of a complete bill.

![Confusion matrix](images/confusion-matrix.png)

## Interface

![Three products and the bill](images/three-products.png)

## Limitations

- One camera cannot identify products that are completely hidden.
- Similar packaging, sudden light changes and moving products around can cause mistakes.

## Built with

Python 3.12, Ultralytics YOLO, PyTorch, ByteTrack, OpenCV, NumPy, Tkinter, Pillow

## Team

Built by a team of four. The source code is not in this repository yet.
