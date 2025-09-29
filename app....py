
import flask
from flask import Flask, request, jsonify
import pickle
import pandas as pd

app = Flask(__name__)

# Load the saved model
try:
    with open('best_model.pkl', 'rb') as file:
        model = pickle.load(file)
except Exception as e:
    model = None
    print(f"Error loading model: {e}")

@app.route('/')
def home():
    return "Amul Stocking Intent Prediction API"

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500

    try:
        # Get data from the request
        data = request.get_json(force=True)
        
        # Convert data to DataFrame - assuming input is a list of dictionaries
        # The column order and names must match the training data
        input_data = pd.DataFrame(data)

        # Make prediction
        prediction = model.predict(input_data)
        # Convert boolean prediction to string
        prediction_result = 'Ready' if prediction[0] else 'Not Ready'


        return jsonify({'prediction': prediction_result})

    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    # This is used when running locally. Gunicorn is used in production.
    app.run(host='0.0.0.0', port=5000)
