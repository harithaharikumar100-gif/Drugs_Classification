from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

# -----------------------------
# Initialize Flask App
# -----------------------------
app = Flask(__name__)

# -----------------------------
# Load Model and Encoder
# -----------------------------
model = pickle.load(open("finalModel (2).pkl", "rb"))
encoder = pickle.load(open("finalEncoder (2).pkl", "rb"))

# -----------------------------
# Age Binning Function
# -----------------------------
def age_binning(age):
    bins = [0, 19, 29, 39, 49, 59, 69, 100]
    labels = ['<20s', '20s', '30s', '40s', '50s', '60s', '>60s']
    return pd.cut([age], bins=bins, labels=labels)[0]

# -----------------------------
# Na_to_K Binning Function
# ⚠ Must match training notebook
# -----------------------------
def na_binning(value):
    bins = [0, 10, 20, 30, 50]
    labels = ['Low', 'Medium', 'High', 'Very High']
    return pd.cut([value], bins=bins, labels=labels)[0]

# -----------------------------
# Home Page
# -----------------------------
@app.route('/')
def home():
    return render_template('index.html')

# -----------------------------
# Prediction Route
# -----------------------------
@app.route('/predict', methods=['POST'])
def predict():

    try:
        # Get form values
        age = int(request.form['Age'])
        sex = request.form['Sex']
        bp = request.form['BP']
        cholesterol = request.form['Cholesterol']
        na_to_k = float(request.form['Na_to_K'])

        # Apply binning
        age_bin = age_binning(age)
        na_bin = na_binning(na_to_k)

        # Arrange input in SAME ORDER as training
        # ['Sex','BP','Cholesterol','Age_Binned','Na_to_K_Binned']
        input_data = np.array([[sex, bp, cholesterol, age_bin, na_bin]])

        # Encode
        encoded_input = encoder.transform(input_data)

        # Predict
        prediction = model.predict(encoded_input)

        return render_template('result.html', prediction=prediction[0])

    except Exception as e:
        return render_template('error.html', error=str(e))


# -----------------------------
# Run App
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)