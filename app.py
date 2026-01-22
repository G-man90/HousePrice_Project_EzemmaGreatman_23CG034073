from flask import Flask, render_template, request
import numpy as np
import joblib
import os

app = Flask(__name__)

# Load trained model
model_path = os.path.join("model", "house_price_model.pkl")
model, scaler = joblib.load(model_path)

@app.route("/", methods=["GET", "POST"])
def home():
    price = None
    if request.method == "POST":
        try:
            # Collect user input
            OverallQual = float(request.form["OverallQual"])
            GrLivArea = float(request.form["GrLivArea"])
            TotalBsmtSF = float(request.form["TotalBsmtSF"])
            GarageCars = float(request.form["GarageCars"])
            FullBath = float(request.form["FullBath"])
            YearBuilt = float(request.form["YearBuilt"])

            # Convert to numpy array
            input_features = np.array([[OverallQual, GrLivArea, TotalBsmtSF, GarageCars, FullBath, YearBuilt]])
            input_scaled = scaler.transform(input_features)

            # Predict
            price = model.predict(input_scaled)[0]
            price = round(price, 2)
        except Exception as e:
            price = f"Error: {e}"

    return render_template("index.html", price=price)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
