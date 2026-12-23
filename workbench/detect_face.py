"""Find an initial frontal-face box for the fusion renderer."""
import json
import sys

import cv2
import numpy as np


if __name__ == "__main__":
    data = np.fromfile(sys.argv[1], dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Unable to read image: {sys.argv[1]}")
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    rects, _, weights = detector.detectMultiScale3(
        gray, scaleFactor=1.08, minNeighbors=5, minSize=(50, 50), outputRejectLevels=True
    )
    scored = [
        (list(map(int, rect)), float(weight), int(rect[2]) * int(rect[3]))
        for rect, weight in zip(rects, weights)
    ]
    strong = [item for item in scored if item[1] >= 4.0]
    candidates = strong or scored
    candidates.sort(key=lambda item: (item[1] * item[2], item[1], item[2]), reverse=True)
    print(json.dumps([item[0] for item in candidates]))
