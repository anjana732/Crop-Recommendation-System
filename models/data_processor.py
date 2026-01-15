"""
Data Processing Module with Vedic Math Integration
Loads and preprocesses crop recommendation dataset
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import time
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from models.vedic_math import (
        vedic_normalize, 
        vedic_dot_product,
        urdhva_tiryagbhyam_multiply,
        nikhilam_subtract
    )
except ImportError:
    from vedic_math import (
        vedic_normalize, 
        vedic_dot_product,
        urdhva_tiryagbhyam_multiply,
        nikhilam_subtract
    )


class DataProcessor:
    def __init__(self, use_vedic=True):
        """
        Initialize data processor
        Args:
            use_vedic: Whether to use Vedic Math optimizations
        """
        self.use_vedic = use_vedic
        self.label_encoder = LabelEncoder()
        self.feature_means = None
        self.feature_stds = None
        self.timing_stats = {}
    
    def load_data(self, csv_path):
        """
        Load crop recommendation dataset from CSV
        """
        try:
            df = pd.read_csv(csv_path)
            print(f"Dataset loaded: {df.shape[0]} samples, {df.shape[1]} features")
            return df
        except FileNotFoundError:
            raise FileNotFoundError(f"Dataset not found at {csv_path}. Please ensure the CSV file is in the data/ directory.")
    
    def preprocess(self, df):
        """
        Preprocess data using Vedic Math optimizations
        """
        start_time = time.time()
        
        # Separate features and target
        feature_columns = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
        target_column = 'label'  # Assuming 'label' or 'crop' is the target column
        
        # Check for alternative column names
        if 'label' not in df.columns:
            if 'crop' in df.columns:
                target_column = 'crop'
            elif 'Crop' in df.columns:
                target_column = 'Crop'
            else:
                # Use last column as target
                target_column = df.columns[-1]
        
        X = df[feature_columns].values
        y = df[target_column].values
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Normalize features using Vedic Math
        if self.use_vedic:
            X_normalized = self._normalize_vedic(X)
        else:
            X_normalized = self._normalize_standard(X)
        
        preprocessing_time = time.time() - start_time
        self.timing_stats['preprocessing'] = preprocessing_time
        
        return X_normalized, y_encoded, y
    
    def _normalize_vedic(self, X):
        """
        Normalize features using Vedic Math methods
        """
        X_normalized = np.zeros_like(X, dtype=float)
        
        for i in range(X.shape[1]):
            feature = X[:, i]
            # Calculate mean and std using Vedic optimizations
            mean = np.mean(feature)
            std = np.std(feature)
            
            # Store for later use in inference
            if self.feature_means is None:
                self.feature_means = np.zeros(X.shape[1])
                self.feature_stds = np.zeros(X.shape[1])
            
            self.feature_means[i] = mean
            self.feature_stds[i] = std
            
            # Normalize using Vedic subtraction
            diff = nikhilam_subtract(feature, mean)
            X_normalized[:, i] = diff / (std + 1e-8)
        
        return X_normalized
    
    def _normalize_standard(self, X):
        """
        Standard normalization for comparison
        """
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_normalized = scaler.fit_transform(X)
        
        # Store means and stds
        self.feature_means = scaler.mean_
        self.feature_stds = scaler.scale_
        
        return X_normalized
    
    def transform_input(self, input_data):
        """
        Transform new input data using stored normalization parameters
        """
        if self.feature_means is None or self.feature_stds is None:
            raise ValueError("Model not fitted. Please preprocess training data first.")
        
        input_array = np.array(input_data).reshape(1, -1)
        
        if self.use_vedic:
            # Use Vedic Math for normalization
            normalized = np.zeros_like(input_array, dtype=float)
            for i in range(input_array.shape[1]):
                diff = nikhilam_subtract(input_array[0, i], self.feature_means[i])
                normalized[0, i] = diff / (self.feature_stds[i] + 1e-8)
            return normalized
        else:
            # Standard normalization
            normalized = (input_array - self.feature_means) / (self.feature_stds + 1e-8)
            return normalized
    
    def get_timing_stats(self):
        """
        Get timing statistics for performance comparison
        """
        return self.timing_stats
    
    def get_label_mapping(self):
        """
        Get mapping of encoded labels to crop names
        """
        return dict(zip(
            range(len(self.label_encoder.classes_)),
            self.label_encoder.classes_
        ))
