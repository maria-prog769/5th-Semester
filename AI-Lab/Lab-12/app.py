from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load the trained model and test accuracy once when Flask starts.
saved_data = joblib.load("model/model.joblib")
model = saved_data["model"]
accuracy = saved_data["accuracy"]


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    error = None
    entered_values = {
        "sweetness": "",
        "sourness": "",
        "weight_g": ""
    }

    if request.method == "POST":
        entered_values = {
            "sweetness": request.form.get("sweetness", "").strip(),
            "sourness": request.form.get("sourness", "").strip(),
            "weight_g": request.form.get("weight_g", "").strip()
        }

        try:
            sweetness = float(entered_values["sweetness"])
            sourness = float(entered_values["sourness"])
            weight_g = float(entered_values["weight_g"])

            if not (0 <= sweetness <= 10):
                error = "Sweetness must be between 0 and 10."
            elif not (0 <= sourness <= 10):
                error = "Sourness must be between 0 and 10."
            elif not (50 <= weight_g <= 300):
                error = "Weight must be between 50 and 300 grams."
            else:
                fruit_input = pd.DataFrame([{
                    "sweetness": sweetness,
                    "sourness": sourness,
                    "weight_g": weight_g
                }])
                prediction = model.predict(fruit_input)[0]

        except ValueError:
            error = "Please enter valid numeric values in all three fields."

    return render_template(
        "index.html",
        prediction=prediction,
        error=error,
        accuracy=accuracy * 100,
        entered_values=entered_values
    )


if __name__ == "__main__":
    app.run(debug=True)
