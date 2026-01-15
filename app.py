"""
Flask Web Application for Crop Recommendation System
"""

from flask import Flask, render_template, request, jsonify
import os
import numpy as np
from models.data_processor import DataProcessor
from models.crop_model import CropRecommendationModel
import time

app = Flask(__name__)

# Global variables
model = None
data_processor = None
model_loaded = False


def initialize_model():
    """
    Initialize or load the trained model
    """
    global model, data_processor, model_loaded
    
    model_path = 'trained_model/crop_model.pkl'
    csv_path = 'data/Crop_recommendation.csv'
    
    # Check if model exists
    if os.path.exists(model_path):
        try:
            model = CropRecommendationModel(use_vedic=True)
            model.load_model(model_path)
            data_processor = model.data_processor
            model_loaded = True
            print("Model loaded successfully")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    else:
        # Train new model if CSV exists
        if os.path.exists(csv_path):
            print("Training new model...")
            try:
                data_processor = DataProcessor(use_vedic=True)
                df = data_processor.load_data(csv_path)
                X, y_encoded, y = data_processor.preprocess(df)
                
                model = CropRecommendationModel(use_vedic=True)
                model.set_data_processor(data_processor)
                model.train(X, y_encoded)
                
                # Create directory if it doesn't exist
                os.makedirs('trained_model', exist_ok=True)
                model.save_model(model_path)
                
                model_loaded = True
                print("Model trained and saved successfully")
                return True
            except Exception as e:
                print(f"Error training model: {e}")
                return False
        else:
            print(f"Dataset not found at {csv_path}")
            return False


@app.route('/', methods=['GET', 'POST'])
def index():
    """
    Main route for crop recommendation
    """
    global model, model_loaded
    
    if not model_loaded:
        initialize_model()
    
    if request.method == 'POST':
        try:
            # Get form data
            N = float(request.form.get('nitrogen', 0))
            P = float(request.form.get('phosphorus', 0))
            K = float(request.form.get('potassium', 0))
            temperature = float(request.form.get('temperature', 0))
            humidity = float(request.form.get('humidity', 0))
            ph = float(request.form.get('ph', 0))
            rainfall = float(request.form.get('rainfall', 0))
            
            # Prepare input data
            input_data = [N, P, K, temperature, humidity, ph, rainfall]
            
            # Get prediction
            if model is None:
                return render_template('index.html', 
                                     error="Model not available. Please ensure the dataset is in data/Crop_recommendation.csv")
            
            start_time = time.time()
            result = model.predict(input_data)
            prediction_time = time.time() - start_time
            
            # Get timing stats
            timing_stats = model.get_timing_stats()
            
            return render_template('index.html',
                                 result=result,
                                 input_data={
                                     'N': N, 'P': P, 'K': K,
                                     'temperature': temperature,
                                     'humidity': humidity,
                                     'ph': ph,
                                     'rainfall': rainfall
                                 },
                                 prediction_time=round(prediction_time * 1000, 2),  # in milliseconds
                                 timing_stats=timing_stats)
        
        except Exception as e:
            return render_template('index.html', error=f"Error: {str(e)}")
    
    # GET request - show form
    return render_template('index.html')


@app.route('/health')
def health():
    """
    Health check endpoint
    """
    return jsonify({
        'status': 'healthy',
        'model_loaded': model_loaded
    })


if __name__ == '__main__':
    # Initialize model on startup
    initialize_model()
    app.run(debug=True, host='0.0.0.0', port=5000)
