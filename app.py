from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# Correct path to model folder
model_path = os.path.join("model", "model.pkl")
scaler_path = os.path.join("model", "scaler.pkl")
encoder_path = os.path.join("model", "label_encoder.pkl")
features_path = os.path.join("model", "feature_columns.pkl")

# Load files
model = joblib.load(model_path)
scaler = joblib.load(scaler_path)
label_encoder = joblib.load(encoder_path)
feature_columns = joblib.load(features_path)

# Home page
@app.route('/')
def index():
    return render_template('index.html')

# Prediction page
@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        try:
            values = []

            for feature in feature_columns:
                value = float(request.form[feature])
                values.append(value)

            input_array = np.array([values])
            input_scaled = scaler.transform(input_array)

            prediction = model.predict(input_scaled)
            result = label_encoder.inverse_transform(prediction)[0]

            return render_template('predict.html',
                                   result=result,
                                   feature_columns=feature_columns)

        except Exception as e:
            return f"Error: {e}"

    return render_template('predict.html',
                           result=None,
                           feature_columns=feature_columns)

if __name__ == "__main__":
    app.run(debug=True)