from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
import os
import uuid
from config import DISEASE_MODELS, CLASS_NAMES
import cv2
from ultralytics import YOLO
import numpy as np



app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

from flask_cors import CORS
CORS(app)

# Load YOLO models dynamically and cache them
loaded_models = {}

def get_model(model_path):
    if model_path not in loaded_models:
        loaded_models[model_path] = YOLO(model_path)
    return loaded_models[model_path]

def predict_and_calculate_area(image_path, model_path, class_names):
    """
    Run YOLO detection and calculate tumor area relative to estimated head area.
    """
    model = get_model(model_path)
    results = model.predict(image_path)
    output = results[0]
    boxes = output.boxes

    # Read image
    img = cv2.imread(image_path)
    h, w, _ = img.shape

    # Estimate head area (largest contour)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    head_area = 0
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        head_area = cv2.contourArea(largest_contour)

    tumor_info = []
    for box in boxes:
        class_id = int(box.cls[0])
        label = class_names[class_id]
        conf = round(box.conf[0].item(), 2)
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        area_pixels = (x2 - x1) * (y2 - y1)
        area_percentage = round((area_pixels / head_area) * 100, 2) if head_area > 0 else 0

        tumor_info.append({
            "class": label,
            "confidence": conf,
            "area_pixels": area_pixels,
            "area_percentage_of_head": area_percentage,
            "bbox": [x1, y1, x2, y2]
        })

    return tumor_info

from flask import send_from_directory

@app.route("/")
def index():
    return send_from_directory("../frontend", "index.html")

@app.route("/<path:path>")
def static_files(path):
    return send_from_directory("../frontend", path)

@app.route("/predict/<disease>", methods=["POST"])
def predict(disease):
    if disease not in DISEASE_MODELS:
        return jsonify({"error": "Disease not supported"}), 400

    if "images" not in request.files:
        return jsonify({"error": "No images uploaded"}), 400

    files = request.files.getlist("images")
    results = []

    for f in files:
        filename = secure_filename(f.filename)
        unique_name = f"{uuid.uuid4()}_{filename}"
        filepath = os.path.join(UPLOAD_FOLDER, unique_name)
        f.save(filepath)

        tumor_info = predict_and_calculate_area(
            filepath,
            DISEASE_MODELS[disease],
            CLASS_NAMES[disease]
        )

        results.append({
            "filename": filename,
            "predictions": tumor_info
        })

    return jsonify({"disease": disease, "results": results})

if __name__ == "__main__":
    app.run(debug=True)
