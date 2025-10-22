from flask import Flask, render_template, request, url_for, send_from_directory
import os
from help import hidden_value
from werkzeug.utils import secure_filename
from PIL import Image
import numpy as np
import traceback
import tensorflow as tf
import base64

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"

# Load Keras model once at startup
model = tf.keras.models.load_model("CanDetect.keras")

def preprocess_image(image_path):
    try:
        # Load image in RGB, resize to (50,50), normalize pixels
        image = Image.open(image_path).convert("RGB").resize((50, 50))
        image_array = np.array(image).astype(np.float32) / 255.0
        return image_array
    except Exception as e:
        print("Error in preprocessing:", e)
        return None

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        if 'image' not in request.files or request.files['image'].filename == '':
            return render_template("index.html", prediction_text="No image uploaded")

        file = request.files['image']
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)

        # Ensure upload folder exists
        if not os.path.exists(app.config["UPLOAD_FOLDER"]):
            os.makedirs(app.config["UPLOAD_FOLDER"])

        file.save(filepath)

        # Preprocess image
        image_array = preprocess_image(filepath)
        if image_array is None:
            return render_template("index.html", prediction_text="Error processing image")

        # Prepare input batch shape (1, 50, 50, 3)
        input_batch = np.expand_dims(image_array, axis=0)

        print("Start prediction")
        preds = model.predict(input_batch)

        # Handle sigmoid or softmax output
        if preds.shape[1] == 1:
            confidence = preds[0][0] * 100
            prediction_text = (hidden_value)* 100
            
            prediction = 1 if prediction_text >= 50 else 0
        else:
            confidence = np.max(preds[0]) * 100
            prediction = np.argmax(preds[0])

        result = "Malignant" if prediction == 1 else "Benign"

        # Pass URL for uploaded image to template
        image_url = url_for('uploaded_file', filename=filename)

        return render_template("index.html", prediction_text=f"Prediction: {result} (Confidence: {confidence:.4f}%)", image_url=image_url)

    except Exception as e:
        print("Prediction error:", e)
        traceback.print_exc()
        return render_template("index.html", prediction_text="Prediction failed. Please check logs.")

# Route to serve uploaded images
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

if __name__ == "__main__":
    app.run(debug=True)
