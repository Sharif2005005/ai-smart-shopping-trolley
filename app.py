"""The screen. Run:  python app.py            (webcam)
                    python app.py video.mp4   (recorded video)"""
import json
import os
import sys
import time
import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk

import config
from cart import Cart, load_prices
from detector import Detector
from motion import MotionDetector

BOX_FILE = "box.json"       # remembers where the box is in the picture
EMPTY_FILE = "empty_box.png"  # picture of the empty box (button "Save empty box")


class App:
    def __init__(self, window, video=None):
        self.window, self.video = window, video
        if video:
            self.camera = cv2.VideoCapture(video)
        else:
            self.camera = cv2.VideoCapture(config.CAMERA, cv2.CAP_DSHOW)
            self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            config.lock_camera(self.camera)
        ok, frame = self.camera.read()
        if not ok:
            raise SystemExit("No picture. Is the webcam connected? Try CAMERA = 1 in config.py")

        self.height, self.width = frame.shape[:2]
        self.frame_number = 0
        self.last_time = time.time()
        self.box = self.load_box()
        prices = load_prices()
        self.detector = Detector(prices)
        self.motion = MotionDetector()
        self.cart = Cart(prices)
        self.last_frame = frame
        self.load_empty_box()
        self.build_screen()

    # ---------- the box area ----------
    def load_box(self):
        if os.path.exists(BOX_FILE):
            with open(BOX_FILE) as file:
                x1, y1, x2, y2 = json.load(file)
            if x2 <= self.width and y2 <= self.height:
                return x1, y1, x2, y2
        w, h = self.width, self.height
        return w // 4, h // 4, w * 3 // 4, h * 3 // 4

    def mouse_down(self, event):
        self.drag_start = event.x, event.y

    def mouse_up(self, event):
        (ax, ay), (bx, by) = self.drag_start, (event.x, event.y)
        x1, x2 = sorted((min(max(ax, 0), self.width), min(max(bx, 0), self.width)))
        y1, y2 = sorted((min(max(ay, 0), self.height), min(max(by, 0), self.height)))
        if x2 - x1 > 50 and y2 - y1 > 50:
            self.box = x1, y1, x2, y2
            with open(BOX_FILE, "w") as file:
                json.dump(self.box, file)
            self.cart.set_empty_box(None, self.box)     # old empty-box picture no longer fits
            if os.path.exists(EMPTY_FILE):
                os.remove(EMPTY_FILE)

    # ---------- the empty box ----------
    def save_empty_box(self):
        """Button: the box is empty now. Remember how it looks."""
        x1, y1, x2, y2 = self.box
        gray = cv2.cvtColor(self.last_frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        cv2.imwrite(EMPTY_FILE, gray)
        self.cart.set_empty_box(gray, self.box)
        self.messages.append("Empty box saved")

    def load_empty_box(self):
        x1, y1, x2, y2 = self.box
        if os.path.exists(EMPTY_FILE):
            gray = cv2.imread(EMPTY_FILE, cv2.IMREAD_GRAYSCALE)
            if gray.shape == (y2 - y1, x2 - x1):
                self.cart.set_empty_box(gray, self.box)

    def is_inside(self, product):
        x, y = product.centre
        x1, y1, x2, y2 = self.box
        return x1 <= x <= x2 and y1 <= y <= y2

    # ---------- one frame ----------
    def step(self):
        ok, frame = self.camera.read()
        if not ok:
            return False
        self.frame_number += 1
        if self.video:
            now = self.frame_number / (self.camera.get(cv2.CAP_PROP_FPS) or 30)
        else:
            now = time.time()

        x1, y1, x2, y2 = self.box
        mask, moving = self.motion.update(frame[y1:y2, x1:x2])         # 1. moving?
        products = self.detector.find(frame)                           # 2. which products?
        inside = [p for p in products if self.is_inside(p)]
        checked_before = self.cart.checked
        self.last_frame = frame.copy()                                 # before boxes are drawn on it
        messages = self.cart.update(inside, moving, now, frame)        # 3. update the bill
        self.show(frame, mask, moving, products, messages)             # 4. show everything
        if config.SAVE_CHECKS and self.cart.checked and not checked_before:
            self.save_check(frame, inside, messages)
        return True

    def save_check(self, frame, inside, messages):
        """Keeps a picture and a log line of every bill check, to find mistakes later."""
        os.makedirs("checks", exist_ok=True)
        name = time.strftime("%H%M%S")
        cv2.imwrite(f"checks/{name}.jpg", frame)                       # with the boxes drawn
        seen = ", ".join(f"{p.name} {p.confidence:.0%}" for p in inside) or "nothing"
        bill = ", ".join(f"{n} x{k}" for n, k in self.cart.count().items()) or "empty"
        with open("checks/log.txt", "a") as log:
            log.write(f"{name} | YOLO saw: {seen} | did: {', '.join(messages) or 'no change'} | bill: {bill}\n")

    def loop(self):
        if self.step():
            self.window.after(1, self.loop)
        elif self.video:
            self.status.config(text="End of video")
        else:
            self.status.config(text="The webcam stopped. Check the cable and restart.")

    # ---------- drawing ----------
    def build_screen(self):
        self.window.title("AI Smart Shopping Trolley")
        self.picture = tk.Label(self.window)
        self.picture.grid(row=0, column=0, rowspan=6, padx=10, pady=10)
        self.picture.bind("<Button-1>", self.mouse_down)
        self.picture.bind("<ButtonRelease-1>", self.mouse_up)

        self.status = tk.Label(self.window, font=("Segoe UI", 16, "bold"))
        self.status.grid(row=0, column=1, sticky="w")
        self.bill = tk.Label(self.window, font=("Consolas", 14), justify="left", width=34, anchor="nw")
        self.bill.grid(row=1, column=1, sticky="nw")
        self.total = tk.Label(self.window, font=("Segoe UI", 22, "bold"))
        self.total.grid(row=2, column=1, sticky="w")
        self.log = tk.Label(self.window, font=("Segoe UI", 11), fg="gray30", justify="left", anchor="nw")
        self.log.grid(row=3, column=1, sticky="nw")
        self.messages = []
        self.mask_picture = tk.Label(self.window, text="Motion (white = changed)", compound="bottom")
        self.mask_picture.grid(row=4, column=1, sticky="w")
        buttons = tk.Frame(self.window)
        buttons.grid(row=5, column=1, sticky="w")
        tk.Button(buttons, text="New customer", command=self.cart.clear).pack(side="left")
        tk.Button(buttons, text="Save empty box", command=self.save_empty_box).pack(side="left", padx=8)

    def show(self, frame, mask, moving, products, messages):
        x1, y1, x2, y2 = self.box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 160, 0), 2)
        for p in products:
            px1, py1, px2, py2 = p.corners
            cv2.rectangle(frame, (px1, py1), (px2, py2), (0, 200, 0), 2)
            cv2.putText(frame, f"{p.name} {p.confidence:.0%} #{p.id}", (px1, max(py1 - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 2)
        seconds, self.last_time = time.time() - self.last_time, time.time()
        cv2.putText(frame, f"{1 / max(seconds, 0.001):.0f} FPS", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        self.set_image(self.picture, Image.fromarray(frame[:, :, ::-1]))

        white = Image.fromarray(mask.astype(np.uint8) * 255)
        self.set_image(self.mask_picture, white.resize((240, 240 * white.height // white.width)))

        if self.cart.empty_box is None:
            self.status.config(text="Empty the box, then press 'Save empty box'", fg="red")
        else:
            self.status.config(text="Moving... please wait" if moving else "Still",
                               fg="dark orange" if moving else "green")
        lines = [f"{name:<14} x{n:<2} QAR {n * self.cart.prices[name]:6.2f}"
                 for name, n in self.cart.count().items()]
        self.bill.config(text="\n".join(lines) or "The trolley is empty")
        self.total.config(text=f"Total: QAR {self.cart.total():.2f}")
        self.messages = (self.messages + messages)[-5:]
        self.log.config(text="\n".join(self.messages))

    def set_image(self, label, image):
        label.image = ImageTk.PhotoImage(image)      # keep it, or Tkinter loses the picture
        label.config(image=label.image)


if __name__ == "__main__":
    window = tk.Tk()
    app = App(window, sys.argv[1] if len(sys.argv) > 1 else None)
    app.loop()
    window.mainloop()
