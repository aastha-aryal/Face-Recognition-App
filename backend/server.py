import base64
import cv2
import numpy as np
from flask import Flask, jsonify, request

app = Flask(__name__)
finder = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

@app.post("/api/detect")
def detect():
    data = request.json["photo"].split(",")[1]
    pixels = np.frombuffer(base64.b64decode(data), np.uint8)
    gray = cv2.imdecode(pixels, cv2.IMREAD_GRAYSCALE)
    cv2.imwrite("last.jpg", gray)
    faces = finder.detectMultiScale(gray, 1.1, 4)
    for (x, y, w, h) in faces:
        cv2.rectangle(gray, (x, y), (x + w, y + h), (255, 0, 0), 2)
    cv2.imwrite("last_detected.jpg", gray)
    return jsonify(message=f"Faces found: {len(faces)}")

if __name__ == "__main__":
    app.run(port=5000)