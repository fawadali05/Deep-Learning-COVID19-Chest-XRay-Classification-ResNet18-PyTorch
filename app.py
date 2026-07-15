"""
app.py — Flask Web Interface
=============================
Upload a chest X-ray image and get:
  - Predicted class (Normal / Viral Pneumonia / COVID-19)
  - Confidence scores for all 3 classes
  - Grad-CAM heatmap overlay showing where the model focused

Run:
    python app.py

Then open http://127.0.0.1:5000 in your browser.
"""

import io
import os
import base64
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from flask import Flask, render_template, request, jsonify
import cv2

# -- Project imports --
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import (
    DEVICE, BEST_MODEL_PATH, MODEL_NAME, NUM_CLASSES, CLASSES,
    IMG_SIZE, MEAN, STD, TRAINING_MODE, FINETUNE_UNFREEZE_BLOCKS,
)
from src.model import build_model
from src.evaluate import GradCAM, _find_target_layer, denormalise, overlay_heatmap

# ============================================================================
#  Flask App
# ============================================================================
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload

# ============================================================================
#  Load Model (once at startup)
# ============================================================================
print("[INFO] Loading model...")
model = build_model(
    name=MODEL_NAME,
    num_classes=NUM_CLASSES,
    mode=TRAINING_MODE,
    unfreeze_blocks=FINETUNE_UNFREEZE_BLOCKS,
    pretrained=True,
)
model = model.to(DEVICE)
model.eval()

# Try to load trained checkpoint; if missing, use random weights (demo mode)
if BEST_MODEL_PATH.exists():
    state = torch.load(BEST_MODEL_PATH, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    print(f"[INFO] Loaded trained weights from {BEST_MODEL_PATH}")
else:
    print("[WARN] No checkpoint found — using random weights. Run training first!")

# -- Grad-CAM target layer --
target_layer = _find_target_layer(model)
gradcam = GradCAM(model, target_layer)
print(f"[INFO] Grad-CAM hooked to: {target_layer.__class__.__name__}")
print("[INFO] Flask server ready!")


# ============================================================================
#  Image preprocessing for web upload
# ============================================================================
def preprocess_web_image(image: Image.Image) -> torch.Tensor:
    """
    Convert a PIL image to a model-ready tensor.
    Handles grayscale -> RGB conversion.
    """
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    img_np = np.array(image).astype(np.float32) / 255.0
    for c in range(3):
        img_np[:, :, c] = (img_np[:, :, c] - MEAN[c]) / STD[c]
    tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)
    return tensor


# ============================================================================
#  Routes
# ============================================================================
@app.route("/")
def index():
    """Landing / upload page."""
    return render_template("index.html", classes=CLASSES)


@app.route("/predict", methods=["POST"])
def predict():
    """
    Receive an uploaded X-ray, run inference + Grad-CAM,
    return JSON with base64-encoded images for inline display.
    """
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    try:
        # -- Read & preprocess --
        pil_image = Image.open(file.stream)
        input_tensor = preprocess_web_image(pil_image)
        input_tensor = input_tensor.to(DEVICE)

        # -- Inference --
        with torch.no_grad():
            logits = model(input_tensor)
            probs = F.softmax(logits, dim=1).squeeze().cpu().numpy()
            pred_idx = int(logits.argmax(dim=1).item())
            pred_class = CLASSES[pred_idx]

        # -- Grad-CAM --
        heatmap = gradcam(input_tensor, class_idx=pred_idx)

        # Build overlay
        orig_np = denormalise(input_tensor.squeeze(0).cpu())
        overlay_np = overlay_heatmap(orig_np, heatmap, alpha=0.45)

        # Encode both as base64
        orig_b64 = base64.b64encode(
            cv2.imencode(".png", cv2.cvtColor(orig_np, cv2.COLOR_RGB2BGR))[1]
        ).decode("utf-8")
        overlay_b64 = base64.b64encode(
            cv2.imencode(".png", cv2.cvtColor(overlay_np, cv2.COLOR_RGB2BGR))[1]
        ).decode("utf-8")

        # -- Response --
        return jsonify({
            "success": True,
            "prediction": pred_class,
            "prediction_idx": pred_idx,
            "confidence": round(float(probs[pred_idx]) * 100, 2),
            "probabilities": {
                cls: round(float(probs[i]) * 100, 2)
                for i, cls in enumerate(CLASSES)
            },
            "image_original": orig_b64,
            "image_gradcam": overlay_b64,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ============================================================================
#  Main
# ============================================================================
if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  COVID-19 X-Ray Detection — Web Interface")
    print("  Open ->  http://127.0.0.1:5000")
    print("=" * 55 + "\n")
    app.run(debug=True, host="0.0.0.0", port=5000)
