from flask import Flask, request, jsonify
import pickle
import numpy as np
import os

app = Flask(__name__)

# ✅ Load model only once (good practice)
model_path = "./weather_model.pkl"
with open(model_path, "rb") as file:
    model = pickle.load(file)


@app.route("/")
def home():
    return "Weather Prediction API Running"


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        input_data = np.array([[ 
            data["rain"],
            data["temp_max"],
            data["temp_min"],
            data["month_avg_temp_max"],
            data["day_avg_temp_max"],
            data["month_avg_temp_min"],
            data["day_avg_temp_min"],
            data["month_avg_rain"],
            data["day_avg_rain"]
        ]])

        prediction = model.predict(input_data)

        return jsonify({
            "prediction": prediction.tolist()
        })

    except Exception as e:
        return jsonify({"error": str(e)})


# ✅ Render compatible run config
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
