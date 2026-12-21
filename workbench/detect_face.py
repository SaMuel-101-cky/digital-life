"""Find an initial frontal-face box for the fusion renderer."""
import json
import sys

import cv2


if __name__ == "__main__":
    image = cv2.imread(sys.argv[1])
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = detector.detectMultiScale(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
                                      scaleFactor=1.08, minNeighbors=5, minSize=(50, 50))
    print(json.dumps([list(map(int, face)) for face in faces]))
