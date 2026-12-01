from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load model and transformer
model = joblib.load("diabetes_model.pkl")
quantile = joblib.load("quantile.pkl")


def predict_diabetes(Pregnancies, Glucose, SkinThickness, BMI, Age):

    data = pd.DataFrame(
        [[Pregnancies, Glucose, SkinThickness, BMI, Age]],
        columns=[
            "Pregnancies",
            "Glucose",
            "SkinThickness",
            "BMI",
            "Age"
        ]
    )

    data = quantile.transform(data)

    prediction = model.predict(data)

    if prediction[0] == 1:
        return "Person is Diabetic"
    else:
        return "Person is Not Diabetic"


# ---------------- HOME ----------------

@app.route("/")
def home():
    return render_template("index.html")


# ---------------- ABOUT ----------------

@app.route("/about")
def about():
    return render_template("about.html")


# ---------------- METHODOLOGY ----------------

@app.route("/methodology")
def methodology():
    return render_template("methodology.html")


# ---------------- CONTACT ----------------

@app.route("/contact")
def contact():
    return render_template("contact.html")


# ---------------- PREDICTION PAGE ----------------

@app.route("/prediction")
def prediction():
    return render_template("prediction.html")

@app.route("/predict", methods=["POST"])
def predict():
    Pregnancies = float(request.form["Pregnancies"])
    Glucose = float(request.form["Glucose"])
    SkinThickness = float(request.form["SkinThickness"])
    BMI = float(request.form["BMI"])
    Age = float(request.form["Age"])

    result = predict_diabetes(
        Pregnancies,
        Glucose,
        SkinThickness,
        BMI,
        Age
    )

    return render_template(
        "prediction.html",
        prediction_text=result
    )
if __name__ == "__main__": app.run(debug=True)
