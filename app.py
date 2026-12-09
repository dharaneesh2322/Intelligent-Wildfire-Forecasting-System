# home page
import pickle
from flask import Flask, render_template, request

application = Flask(__name__)
app = application

with open(application.root_path + "/models/ridge.pkl", "rb") as model_file:
    ridge_model = pickle.load(model_file)
with open(application.root_path + "/models/scaler.pkl", "rb") as scaler_file:
    standard_scaler = pickle.load(scaler_file)


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    result = None
    error = None

    if request.method == "POST":
        try:
            temperature = float(request.form.get("temp"))
            rh = float(request.form.get("rh"))
            ws = float(request.form.get("ws"))
            rain = float(request.form.get("rain"))
            ffmc = float(request.form.get("ffmc"))
            dmc = float(request.form.get("dmc"))
            isi = float(request.form.get("isi"))
            classes = float(request.form.get("classes"))
            region = float(request.form.get("region"))

            new_data = standard_scaler.transform(
                [[temperature, rh, ws, rain, ffmc, dmc, isi, classes, region]]
            )
            prediction = ridge_model.predict(new_data)
            result = round(float(prediction[0]), 2)

        except Exception as e:
            error = str(e)

    return render_template("predict.html", result=result, error=error)


if __name__ == "__main__":
    app.run(debug=True)
