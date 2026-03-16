from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)

CORS(app)

model = joblib.load("../saved_model.pkl")


@app.route("/predict", methods=["POST"])
def predict():

    data = request.json

    rainfall = float(data["rainfall"])
    temperature = float(data["temperature"])
    soil = float(data["soil"])
    humidity = float(data["humidity"])

    features = np.array([[rainfall, temperature, soil, humidity]])

    prediction = model.predict(features)[0]

    return jsonify({
        "predicted_yield": round(prediction, 2)
    })


if __name__ == "__main__":
    app.run(debug=True)