from flask import Flask, request, jsonify,render_template
import pickle
import numpy as np


#load the training model
model_path='./weather_model.pkl'
with open(model_path, 'rb') as file:
    model=pickle.load(file);

app=Flask(__name__)
@app.route("/")
def home():
    return "Weather Prediction API Running"

@app.route("/predict", methods=["POST"])
def predict():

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

if __name__ == "__main__":
    app.run(debug=True)