from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

MODEL_PATH = os.path.join("models", "hdi_model.pkl")

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        life_expectancy = float(request.form["life_expectancy"])
        expected_schooling = float(request.form["expected_schooling"])
        mean_schooling = float(request.form["mean_schooling"])
        gni = float(request.form["gni"])

        features = np.array([[
            life_expectancy,
            expected_schooling,
            mean_schooling,
            gni
        ]])

        prediction = model.predict(features)[0]

        prediction = round(float(prediction), 3)

        return render_template(
            "result.html",
            prediction=prediction
        )

    except Exception as e:
        return f"Error : {e}"


if __name__ == "__main__":
    app.run(debug=True)