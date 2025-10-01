import os
from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
import io
from PIL import Image
import gdown  # สำหรับดาวน์โหลดไฟล์จาก Google Drive

# -----------------
# 1. การเตรียมโมเดล
# -----------------
app = Flask(__name__)
CORS(app)
IMG_SIZE = (128, 128)
LABELS = ["ขยะทั่วไป", "ขยะเปียก", "ขยะรีไซเคิล", "ขยะอันตราย"]

MODEL_URL = "https://drive.google.com/uc?export=download&id=1O3l_lP5PeSrSPBXZogUt94eqbeeYLw2Y"
MODEL_FILENAME = "waste_classifier_downloaded.h5"

# โหลดโมเดลจาก Google Drive ถ้าไฟล์ยังไม่มี
if not os.path.exists(MODEL_FILENAME):
    print("Downloading model from Google Drive...")
    gdown.download(MODEL_URL, MODEL_FILENAME, quiet=False)
    
# โหลดโมเดล
model = tf.keras.models.load_model(MODEL_FILENAME, compile=False)
print("Model loaded successfully.")

try:
    model = tf.keras.models.load_model(MODEL_FILENAME, compile=False)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# -----------------
# 2. API Endpoint
# -----------------
@app.route("/predict", methods=["POST"])
def classify():
    if model is None:
        return jsonify({"error": "Model not available on server."}), 503

    try:
        uploaded_file = request.files.get("file")
        if not uploaded_file:
            return jsonify({"error": "No image file provided in the request (Expected key: 'file')."}), 400

        img = Image.open(io.BytesIO(uploaded_file.read()))
        img = img.resize(IMG_SIZE)

        img_array = np.array(img, dtype=np.float32)
        if img_array.ndim == 2:
            img_array = np.stack((img_array,) * 3, axis=-1)
        elif img_array.shape[-1] == 4:
            img_array = img_array[..., :3]

        img_array = np.expand_dims(img_array / 255.0, axis=0)

        prediction = model.predict(img_array)
        label_index = int(np.argmax(prediction))
        label = LABELS[label_index]
        confidence = float(np.max(prediction))

        return jsonify({
            "class": label,
            "confidence": confidence,
            "predictions": prediction.tolist()[0]
        })

    except Exception as e:
        print(f"An error occurred during classification: {e}")
        return jsonify({"error": f"Internal server error: {str(e)}"}), 500

# -----------------
# 3. Run Flask
# -----------------
if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5000)
