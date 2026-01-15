"""
Training Script for Crop Recommendation Model
Trains the model and saves it for use in the web application
"""

import os
import sys
from models.data_processor import DataProcessor
from models.crop_model import CropRecommendationModel
import time


def train_and_save_model():
    """
    Train the crop recommendation model and save it
    """
    csv_path = 'data/Crop_recommendation.csv'
    
    # Check if CSV exists
    if not os.path.exists(csv_path):
        print(f"Error: Dataset not found at {csv_path}")
        print("Please place your Crop_recommendation.csv file in the data/ directory")
        return False
    
    print("=" * 60)
    print("Crop Recommendation System - Model Training")
    print("=" * 60)
    print()
    
    # Initialize data processor with Vedic Math
    print("Step 1: Loading and preprocessing data...")
    data_processor = DataProcessor(use_vedic=True)
    
    try:
        df = data_processor.load_data(csv_path)
        X, y_encoded, y = data_processor.preprocess(df)
        
        preprocessing_time = data_processor.get_timing_stats().get('preprocessing', 0)
        print(f"✓ Data preprocessed in {preprocessing_time:.4f} seconds")
        print(f"✓ Features shape: {X.shape}")
        print(f"✓ Number of crop classes: {len(set(y))}")
        print()
    except Exception as e:
        print(f"Error during preprocessing: {e}")
        return False
    
    # Train model
    print("Step 2: Training Random Forest classifier...")
    model = CropRecommendationModel(use_vedic=True)
    model.set_data_processor(data_processor)
    
    try:
        accuracy = model.train(X, y_encoded)
        training_time = model.get_timing_stats().get('training', 0)
        print(f"✓ Model trained in {training_time:.4f} seconds")
        print(f"✓ Model accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print()
    except Exception as e:
        print(f"Error during training: {e}")
        return False
    
    # Save model
    print("Step 3: Saving trained model...")
    os.makedirs('trained_model', exist_ok=True)
    model_path = 'trained_model/crop_model.pkl'
    
    try:
        model.save_model(model_path)
        print(f"✓ Model saved to {model_path}")
        print()
    except Exception as e:
        print(f"Error saving model: {e}")
        return False
    
    # Performance comparison
    print("Step 4: Performance comparison...")
    print("Comparing Vedic Math vs Standard operations...")
    
    # Test with sample input
    sample_input = [80, 40, 50, 25, 60, 7.0, 200]
    
    # Vedic Math prediction
    start = time.time()
    result_vedic = model.predict(sample_input)
    time_vedic = time.time() - start
    
    print(f"✓ Prediction time (Vedic Math): {time_vedic*1000:.2f} ms")
    print(f"✓ Recommended crop: {result_vedic['recommended_crop']}")
    print(f"✓ Confidence: {result_vedic['confidence']}%")
    print()
    
    print("=" * 60)
    print("Training completed successfully!")
    print("=" * 60)
    print()
    print("You can now run the web application with: python app.py")
    
    return True


if __name__ == '__main__':
    success = train_and_save_model()
    sys.exit(0 if success else 1)
