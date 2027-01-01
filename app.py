from flask import Flask, render_template, request, jsonify
import pickle
from flask_cors import CORS
import numpy as np

app = Flask(__name__)
CORS(app)

# Load the model and scaler
with open('heart_disease_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        # ✅ Use exact same order as in training
        features = [
            float(data['age']),
            float(data['sex']),
            float(data['cp']),
            float(data['trestbps']),
            float(data['chol']),
            float(data['fbs']),
            float(data['restecg']),
            float(data['thalach']),
            float(data['exang']),
            float(data['oldpeak']),
            float(data['slope']),
            float(data['ca']),
            float(data['thal'])
        ]

        print(f"Input features (raw): {features}")

        # Convert and scale
        features_array = np.array(features).reshape(1, -1)
        features_scaled = scaler.transform(features_array)
        print(f"Scaled features: {features_scaled}")

        # Predict
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0]
        print(f"Prediction: {prediction}, Probabilities: {probability}")

        result = {
            'prediction': int(prediction),
            'prediction_text': 'Heart Disease Detected' if prediction == 1 else 'No Heart Disease',
            'probability': {
                'disease': round(float(probability[1]) * 100, 2),
                'healthy': round(float(probability[0]) * 100, 2)
            }
        }

        return jsonify(result)

    except Exception as e:
        print(f"Error: {str(e)}")
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)