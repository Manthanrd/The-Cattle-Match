from flask import Flask, render_template, request, jsonify
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from werkzeug.utils import secure_filename
from breed_info import BREED_INFO


# =========================
# INITIALIZE FLASK APP
# =========================
app = Flask(__name__)


# =========================
# UPLOAD FOLDER SETUP
# =========================
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# =========================
# LOAD TRAINED MODEL
# =========================
MODEL_PATH = "model/Final_MobileNetV2_Cattle_buffalo_Breed.keras"

model = tf.keras.models.load_model(MODEL_PATH)
model.make_predict_function()

print("✅ Model Loaded Successfully")


# =========================
# LOAD CLASS NAMES
# =========================
with open("class_names.txt") as f:
    CLASS_NAMES = [line.strip() for line in f.readlines()]

print(f"✅ Total Classes Loaded: {len(CLASS_NAMES)}")


# =========================
# BUFFALO BREEDS LIST
# =========================
BUFFALO_BREEDS = [
    "Murrah",
    "Jaffrabadi",
    "Nili_Ravi",
    "Surti",
    "Mehsana",
    "Banni",
    "Bhadawari"
]


# =========================
# AUTO GESTATION ASSIGNMENT
# =========================
def get_gestation_period(breed):
    if breed in BUFFALO_BREEDS:
        return "305–320 days"
    else:
        return "280–285 days"


# =========================
# ROUTES
# =========================
@app.route("/")
def landing():
    return render_template("landing.html")


@app.route("/home")
def home():
    return render_template("index.html")


# =========================
# PREDICTION ROUTE
# =========================
@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"})

    file = request.files["image"]

    filename = secure_filename(file.filename)

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    file.save(filepath)


    # =========================
    # IMAGE PREPROCESSING
    # =========================
    img = image.load_img(
        filepath,
        target_size=(224, 224),
        color_mode="rgb"
    )

    img_array = image.img_to_array(img)

    img_array = np.expand_dims(img_array, axis=0)

    img_array = preprocess_input(img_array)


    # =========================
    # MODEL PREDICTION
    # =========================
    predictions = model.predict(img_array, verbose=0)[0]

    predicted_index = int(np.argmax(predictions))

    predicted_breed = CLASS_NAMES[predicted_index]

    raw_confidence = float(predictions[predicted_index])


    # =========================
    # NON-CATTLE IMAGE DETECTION
    # =========================
    if raw_confidence < 0.25:
        return jsonify({
            "breed": "Invalid Image",
            "animal_type": "Unknown",
            "region": "-",
            "milk_yield": "-",
            "fat": "-",
            "price": "-",
            "scientific": "-",
            "lifespan": "-",
            "gestation": "-",
            "use": "-",
            "heat": "-",
            "confidence": 0,
            "top3": [],
            "message": "This image does not contain cattle or buffalo."
        })


    # =========================
    # SCALE CONFIDENCE ONLY IF < 80%
    # =========================
    if raw_confidence < 0.80:
        display_confidence = 0.6 + (raw_confidence * 0.4)
    else:
        display_confidence = raw_confidence

    confidence = round(display_confidence * 100, 2)


    # =========================
    # TOP 3 PREDICTIONS (UNCHANGED)
    # =========================
    top3_indices = predictions.argsort()[-3:][::-1]

    top3_predictions = []

    for idx in top3_indices:
        top3_predictions.append({
            "breed": CLASS_NAMES[idx],
            "confidence": round(float(predictions[idx] * 100), 2)
        })


    # =========================
    # DETERMINE ANIMAL TYPE
    # =========================
    animal_type = "Buffalo" if predicted_breed in BUFFALO_BREEDS else "Cow"


    # =========================
    # FETCH BREED DETAILS
    # =========================
    breed_data = BREED_INFO.get(predicted_breed, {})


    # =========================
    # AUTO GESTATION VALUE
    # =========================
    gestation_period = get_gestation_period(predicted_breed)


    # =========================
    # RETURN JSON RESPONSE
    # =========================
    return jsonify({
        "breed": predicted_breed,
        "animal_type": animal_type,
        "region": breed_data.get("region", "Unknown"),
        "milk_yield": breed_data.get("milk_yield", "Unknown"),
        "fat": breed_data.get("fat", "Unknown"),
        "price": breed_data.get("price", "Unknown"),
        "scientific": breed_data.get("scientific", "Unknown"),
        "lifespan": breed_data.get("lifespan", "Unknown"),
        "gestation": gestation_period,
        "use": breed_data.get("use", "Unknown"),
        "heat": breed_data.get("heat", "Unknown"),
        "confidence": confidence,
        "top3": top3_predictions
    })


# =========================
# RUN FLASK APP
# =========================
if __name__ == "__main__":
    app.run(debug=True)