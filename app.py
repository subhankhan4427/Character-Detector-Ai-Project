"""Local Flask demo for one handwritten EMNIST character at a time."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

from character_model import CharacterCNN
from data_utils import ROOT, prepare_user_image

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
MODEL_PATH = ROOT / "models" / "character_cnn.pt"
model = None
labels = None


def load_model() -> None:
    global model, labels
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Train first with `python train.py`.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    labels = checkpoint["labels"]
    model = CharacterCNN(len(labels))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/health")
def health():
    return jsonify({"status": "ready" if model is not None else "model_missing", "classes": len(labels or [])})


@app.post("/api/predict")
def predict():
    if model is None:
        return jsonify({"error": "Model is unavailable. Run python train.py first."}), 503
    category = request.form.get("category", "all") if "image" in request.files else (request.get_json(silent=True) or {}).get("category", "all")
    if category not in {"all", "digit", "letter"}:
        return jsonify({"error": "Choose all characters, digits, or letters."}), 400
    try:
        if "image" in request.files:
            image = Image.open(request.files["image"].stream)
        else:
            payload = request.get_json(silent=True) or {}
            data_url = payload.get("image", "")
            if not data_url.startswith("data:image/png;base64,"):
                return jsonify({"error": "Please provide a PNG drawing or image file."}), 400
            image = Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1], validate=True)))
        pixels = prepare_user_image(image)
    except (ValueError, UnidentifiedImageError, OSError) as error:
        return jsonify({"error": str(error)}), 400
    input_tensor = torch.from_numpy(pixels.astype(np.float32)[None, None] / 255)
    with torch.inference_mode():
        logits = model(input_tensor)[0]
    selected_indices = [
        index for index, label in enumerate(labels)
        if category == "all" or (category == "digit" and label.isdigit()) or (category == "letter" and label.isalpha())
    ]
    probabilities = torch.softmax(logits[selected_indices], dim=0)
    values, local_indices = torch.topk(probabilities, min(5, len(selected_indices)))
    indices = [selected_indices[int(index)] for index in local_indices]
    best_confidence = round(float(values[0]) * 100, 1)
    shown_count = 1 if best_confidence >= 70 else 2
    processed = Image.fromarray(pixels).resize((112, 112), Image.Resampling.NEAREST)
    buffer = io.BytesIO()
    processed.save(buffer, format="PNG")
    return jsonify(
        {
            "predictions": [
                {"character": labels[int(index)], "confidence": round(float(value) * 100, 1)}
                for value, index in zip(values[:shown_count], indices[:shown_count])
            ],
            "other_guesses": [
                {"character": labels[int(index)], "confidence": round(float(value) * 100, 1)}
                for value, index in zip(values[shown_count:], indices[shown_count:])
            ],
            "category": category,
            "processed_image": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"),
            "note": "Single character only. Confidence is a model score, not a guarantee.",
        }
    )


if __name__ == "__main__":
    load_model()
    app.run(host="127.0.0.1", port=5000, debug=False)
