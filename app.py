import numpy as np
import pickle
from flask import Flask, request, render_template

# Initialize the Flask application
app = Flask(__name__)

# Load the trained model and scalers
model = pickle.load(open('model.pkl', 'rb'))
time_scaler = pickle.load(open('time_scaler.pkl', 'rb'))
amount_scaler = pickle.load(open('amount_scaler.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get the input values from the form
        # The form now sends 18 values: Time, V1-V16, Amount
        input_features = [float(x) for x in request.form.values()]
        
        time_val = input_features[0]
        v_features = input_features[1:17]  # V1 to V16 (changed from 1:29)
        amount_val = input_features[17]    # Amount is now at index 17 (changed from 29)
        
# Scale the Time and Amount features
        scaled_time = time_scaler.transform(np.array([[time_val]]))[0, 0]
        scaled_amount = amount_scaler.transform(np.array([[amount_val]]))[0, 0]
        
        # Combine all features for prediction
        # Order must match the training data: V1-V16, scaled_amount, scaled_time
        final_features = np.array(v_features + [scaled_amount, scaled_time]).reshape(1, -1)

        # Make prediction
        prediction = model.predict(final_features)
        prediction_proba = model.predict_proba(final_features)

        # Determine the result text
        if prediction[0] == 1:
            result_text = "This transaction is likely to be FRAUDULENT."
            confidence = f"Confidence: {prediction_proba[0][1]*100:.2f}%"
        else:
            result_text = "This transaction appears to be legitimate."
            confidence = f"Confidence: {prediction_proba[0][0]*100:.2f}%"

        return render_template('index.html', prediction_text=result_text, confidence_text=confidence)

    except Exception as e:
        return render_template('index.html', prediction_text=f"Error processing input: {e}")

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5000)  # Added host and port for clarity