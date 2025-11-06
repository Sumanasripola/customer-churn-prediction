from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np
import pandas as pd # Import pandas
import os

# Initialize the Flask app
app = Flask(__name__)
CORS(app)  # Enable Cross-Origin Resource Sharing

# --- Load All Model Artifacts ---
# We now only load the single pipeline file
try:
    model_pipeline = pickle.load(open('model.pkl', 'rb'))
    print("Model pipeline (model.pkl) loaded successfully!")
    
    # Define the exact feature *inputs* we expect from the frontend
    # This list does NOT include our new engineered features
    feature_order = [
        'age', 'gender', 'subscription_type', 'watch_hours', 
        'last_login_days', 'region', 'device', 'monthly_fee', 
        'payment_method', 'number_of_profiles', 'avg_watch_time_per_day', 
        'favorite_genre'
    ]

except FileNotFoundError:
    print("Error: 'model.pkl' not found.")
    print("Please run the 'model.py' training script first.")
    model_pipeline = None # Set to None to handle error gracefully
except Exception as e:
    print(f"An error occurred loading the model file: {e}")
    model_pipeline = None

# --- Define the Prediction Endpoint ---
@app.route('/predict', methods=['POST'])
def predict():
    if model_pipeline is None:
        return jsonify({'error': 'Model is not loaded. Please check server logs.'}), 500

    try:
        # Get the JSON data from the frontend
        data = request.json
        
        # --- NEW: Preprocess the Input Data ---
        
        # 1. Create a dictionary from the input data
        # Use .get() to avoid errors if a key is missing
        input_data = {}
        for col in feature_order:
            input_data[col] = data.get(col)
            if input_data[col] is None:
                return jsonify({'error': f'Missing input value for: {col}'}), 400

        # 2. Create the new engineered features
        try:
            # Ensure types are correct for calculation
            wh = float(input_data['watch_hours'])
            mf = float(input_data['monthly_fee'])
            lld = float(input_data['last_login_days'])
            
            input_data['value_for_money'] = wh / (mf + 1)
            input_data['engagement_score'] = wh / (lld + 1)
        except ValueError:
            return jsonify({'error': 'Invalid numeric input for watch_hours, monthly_fee, or last_login_days.'}), 400
        except Exception as e:
             # Catch other potential math errors
             input_data['value_for_money'] = 0
             input_data['engagement_score'] = 0

        # 3. Convert the single data point into a pandas DataFrame
        # The pipeline was trained on a DataFrame and expects one for prediction
        final_df = pd.DataFrame([input_data])
        
        # --- DELETED ---
        # All the old logic for label encoding and scaling is gone.
        
        # --- Scale and Predict ---
        
        # 1. Make prediction (The pipeline handles ALL preprocessing)
        prediction = model_pipeline.predict(final_df)
        prediction_proba = model_pipeline.predict_proba(final_df)
        
        # --- Format the Output (no change from your original) ---
        churn_probability = prediction_proba[0][1] # Probability of "Churn" (class 1)
        
        if prediction[0] == 1:
            result_text = "Churn"
        else:
            result_text = "No Churn"
            
        # Send the result back to the frontend as JSON
        return jsonify({
            'prediction': result_text,
            'probability': f"{churn_probability * 100:.2f}%"
        })

    except Exception as e:
        print(f"Error during prediction: {e}")
        return jsonify({'error': 'An error occurred during prediction.'}), 500

# --- Run the Server ---
if __name__ == '__main__':
    # Use os.environ.get to make it flexible for deployment
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=True, port=port)