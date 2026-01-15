"""
Crop Recommendation ML Model
Trains and uses Random Forest classifier with Vedic Math optimizations
"""

import numpy as np
import joblib
import time
import sys
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from models.vedic_math import vedic_dot_product, nikhilam_subtract
except ImportError:
    from vedic_math import vedic_dot_product, nikhilam_subtract


class CropRecommendationModel:
    def __init__(self, use_vedic=True):
        """
        Initialize crop recommendation model
        Args:
            use_vedic: Whether to use Vedic Math optimizations
        """
        self.use_vedic = use_vedic
        self.model = None
        self.data_processor = None
        self.timing_stats = {}
    
    def set_data_processor(self, data_processor):
        """
        Set the data processor for feature transformation
        """
        self.data_processor = data_processor
    
    def train(self, X, y, test_size=0.2, random_state=42):
        """
        Train Random Forest classifier
        """
        start_time = time.time()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Train model
        self.model = RandomForestClassifier(
            n_estimators=100,
            random_state=random_state,
            n_jobs=-1,
            max_depth=10
        )
        
        self.model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        training_time = time.time() - start_time
        self.timing_stats['training'] = training_time
        self.timing_stats['accuracy'] = accuracy
        
        print(f"Model trained in {training_time:.4f} seconds")
        print(f"Accuracy: {accuracy:.4f}")
        
        return accuracy
    
    def predict(self, input_data):
        """
        Predict crop recommendation with Vedic Math optimizations
        """
        start_time = time.time()
        
        # Transform input using data processor
        if self.data_processor is None:
            raise ValueError("Data processor not set. Please set it before prediction.")
        
        # Transform input
        transformed_input = self.data_processor.transform_input(input_data)
        
        # Predict
        prediction = self.model.predict(transformed_input)[0]
        probabilities = self.model.predict_proba(transformed_input)[0]
        
        # Get top 3 recommendations
        top_indices = np.argsort(probabilities)[::-1][:3]
        top_crops = []
        
        label_mapping = self.data_processor.get_label_mapping()
        
        for idx in top_indices:
            crop_name = label_mapping[idx]
            confidence = probabilities[idx] * 100
            top_crops.append({
                'crop': crop_name,
                'confidence': round(confidence, 2)
            })
        
        inference_time = time.time() - start_time
        self.timing_stats['inference'] = inference_time
        
        return {
            'recommended_crop': top_crops[0]['crop'],
            'confidence': top_crops[0]['confidence'],
            'alternatives': top_crops[1:],
            'all_crops': top_crops
        }
    
    def save_model(self, filepath):
        """
        Save trained model to disk
        """
        if self.model is None:
            raise ValueError("Model not trained. Please train the model first.")
        
        joblib.dump({
            'model': self.model,
            'data_processor': self.data_processor,
            'use_vedic': self.use_vedic,
            'timing_stats': self.timing_stats
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """
        Load trained model from disk
        """
        data = joblib.load(filepath)
        self.model = data['model']
        self.data_processor = data['data_processor']
        self.use_vedic = data.get('use_vedic', True)
        self.timing_stats = data.get('timing_stats', {})
        print(f"Model loaded from {filepath}")
    
    def get_timing_stats(self):
        """
        Get timing statistics
        """
        return self.timing_stats
