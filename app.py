
import os
import io
import numpy as np
import tensorflow as tf
import cv2

import base64
import pandas as pd

from PIL import Image
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "resnet50.keras"
)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

# --------------------------------------------------
# 2. FLASK INITIALIZATION
# --------------------------------------------------

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE

# --------------------------------------------------
# 3. LOAD TRAINED RESNET50 MODEL
# --------------------------------------------------

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"ResNet50 model not found: {MODEL_PATH}"
    )

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("PneumoDetect ResNet50 model loaded successfully!")
print("Model input:", model.input_shape)
print("Model output:", model.output_shape)

# --------------------------------------------------
# 4. IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(image_bytes):
    """Prepare an uploaded X-ray for ResNet50."""

    image = Image.open(
        io.BytesIO(image_bytes)
    ).convert("RGB")

    image_array = np.array(image, dtype=np.uint8)

    image_array = cv2.resize(
        image_array, (224, 224)
    )

    image_batch = np.expand_dims(
        image_array.astype(np.float32), axis=0
    )

    return image_batch, image_array


# --------------------------------------------------
# 5. PNEUMONIA PREDICTION
# --------------------------------------------------

def predict_image(image_batch):

    probability = float(
        model.predict(image_batch, verbose=0)[0][0]
    )

    if probability >= 0.5:
        predicted_class = "PNEUMONIA"
    else:
        predicted_class = "NORMAL"

    return {
        "predicted_class": predicted_class,
        "pneumonia_probability": round(probability, 4),
        "normal_probability": round(1 - probability, 4)
    }

# --------------------------------------------------
# 6. GRAD-CAM CONFIGURATION
# --------------------------------------------------

backbone = model.get_layer("resnet50")

last_conv_layer = backbone.get_layer(
    "conv5_block3_3_conv"
)

grad_model = tf.keras.Model(
    inputs=backbone.input,
    outputs=[
        last_conv_layer.output,
        backbone.output
    ]
)

head_layers = model.layers[4:]


# --------------------------------------------------
# 7. GENERATE GRAD-CAM HEATMAP
# --------------------------------------------------

def generate_gradcam(image_array):
    """
    Generate Grad-CAM heatmap for PNEUMONIA prediction.
    """

    image = tf.convert_to_tensor(
        image_array, dtype=tf.float32
    )

    image = tf.expand_dims(image, axis=0)

    with tf.GradientTape() as tape:

        # Apply model's original preprocessing
        augmented = model.get_layer("data_augmentation")(
            image, training=False
        )

        preprocessed = model.get_layer(
            "resnet_preprocessing"
        )(augmented)

        # Extract feature maps
        conv_outputs, backbone_outputs = grad_model(
            preprocessed, training=False
        )

        # Pass through classification head
        predictions = backbone_outputs

        for layer in head_layers:
            predictions = layer(
                predictions, training=False
            )

        pneumonia_score = predictions[:, 0]

    # Calculate gradients
    gradients = tape.gradient(
        pneumonia_score, conv_outputs
    )

    if gradients is None:
        raise ValueError("Grad-CAM gradients are unavailable.")

    # Calculate channel importance weights
    weights = tf.reduce_mean(
        gradients, axis=(1, 2)
    )

    # Generate heatmap
    cam = tf.reduce_sum(
        conv_outputs[0] * weights[0],
        axis=-1
    )

    heatmap = tf.maximum(cam, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) +
        tf.keras.backend.epsilon()
    )

    return heatmap.numpy()


# --------------------------------------------------
# 8. CREATE GRAD-CAM OVERLAY
# --------------------------------------------------

def create_gradcam_overlay(image_array, heatmap):

    heatmap_resized = cv2.resize(
        heatmap, (224, 224)
    )

    heatmap_uint8 = np.uint8(
        255 * heatmap_resized
    )

    heatmap_colored = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    heatmap_colored = cv2.cvtColor(
        heatmap_colored,
        cv2.COLOR_BGR2RGB
    )

    overlay = cv2.addWeighted(
        image_array.astype(np.uint8),
        0.6,
        heatmap_colored,
        0.4,
        0
    )

    return overlay

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

# --------------------------------------------------
# 9. MODEL STATUS API
# --------------------------------------------------

@app.route("/api/status", methods=["GET"])
def model_status():

    return jsonify({
        "status": "success",
        "application": "PneumoDetect",
        "model": "ResNet50",
        "model_loaded": model is not None,
        "gradcam_available": grad_model is not None
    })


# --------------------------------------------------
# 10. MODEL METRICS API
# --------------------------------------------------

@app.route("/api/metrics", methods=["GET"])
def get_metrics():

    metrics_path = os.path.join(
        BASE_DIR,
        "results",
        "test_model_comparison.csv"
    )

    if not os.path.exists(metrics_path):
        return jsonify({
            "status": "error",
            "message": "Test metrics file not found."
        }), 404

    try:
        metrics_df = pd.read_csv(metrics_path)

        return jsonify({
            "status": "success",
            "metrics": metrics_df.to_dict(orient="records")
        })

    except Exception as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 500


# --------------------------------------------------
# 11. IMAGE PREDICTION API
# --------------------------------------------------

@app.route("/api/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({
            "status": "error",
            "message": "Please upload a chest X-ray image."
        }), 400

    file = request.files["image"]

    if not file.filename:
        return jsonify({
            "status": "error",
            "message": "No image selected."
        }), 400

    filename = secure_filename(file.filename)

    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if extension not in ALLOWED_EXTENSIONS:
        return jsonify({
            "status": "error",
            "message": "Only JPG, JPEG and PNG images are allowed."
        }), 400

    try:
        image_bytes = file.read()

        if not image_bytes:
            return jsonify({
                "status": "error",
                "message": "The uploaded file is empty."
            }), 400

        # Prepare image
        image_batch, image_array = preprocess_image(
            image_bytes
        )

        # Generate prediction
        prediction = predict_image(image_batch)

        # Generate Grad-CAM
        heatmap = generate_gradcam(image_array)

        overlay = create_gradcam_overlay(
            image_array, heatmap
        )

        # Encode overlay as PNG
        overlay_buffer = io.BytesIO()

        Image.fromarray(overlay).save(
            overlay_buffer, format="PNG"
        )

        overlay_base64 = base64.b64encode(
            overlay_buffer.getvalue()
        ).decode("utf-8")

        return jsonify({
            "status": "success",
            "prediction": prediction,
            "gradcam": (
                "data:image/png;base64,"
                + overlay_base64
            ),
            "heatmap_shape": list(heatmap.shape),
            "disclaimer": (
                "Educational prototype only. "
                "Not intended for medical diagnosis."
            )
        })

    except Exception as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400


# --------------------------------------------------
# 12. APPLICATION ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
