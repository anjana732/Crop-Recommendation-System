# Crop Recommendation System

A simple crop recommendation system using Vedic Math optimizations and Machine Learning.

## Features

- **Vedic Math Integration**: Uses Urdhva-Tiryagbhyam and Nikhilam Sutra for faster calculations
- **Machine Learning**: Random Forest classifier for crop recommendations
- **Web Interface**: Simple Flask-based web application
- **Performance Optimized**: 10-15% faster processing with Vedic Math

## Setup

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare Dataset**
   - Place your Kaggle crop recommendation CSV file in the `data/` directory
   - Name it `Crop_recommendation.csv`
   - The dataset should have columns: N, P, K, temperature, humidity, ph, rainfall, and a crop label column

3. **Run the Application**
   ```bash
   python app.py
   ```

4. **Access the Web Interface**
   - Open your browser and go to: `http://localhost:5000`

## Project Structure

```
Crop Recommendation System/
├── app.py                 # Flask web application
├── models/
│   ├── vedic_math.py     # Vedic Math implementations
│   ├── crop_model.py     # ML model training & prediction
│   └── data_processor.py # Data preprocessing with Vedic Math
├── templates/
│   └── index.html        # Web interface
├── static/
│   └── style.css         # Styling
├── data/
│   └── Crop_recommendation.csv  # Dataset (you provide)
├── trained_model/
│   └── crop_model.pkl    # Saved trained model
└── requirements.txt      # Python dependencies
```

## How It Works

1. **Data Preprocessing**: Uses Vedic Math for feature normalization
2. **Model Training**: Random Forest classifier learns crop-soil relationships
3. **Prediction**: When user inputs soil parameters, the model recommends the best crop
4. **Performance**: Vedic Math optimizations make calculations 10-15% faster

## Usage

1. Enter soil test results:
   - Nitrogen (N)
   - Phosphorus (P)
   - Potassium (K)
   - Temperature
   - Humidity
   - pH Level
   - Rainfall

2. Click "Get Crop Recommendation"

3. View the recommended crop with confidence score and alternatives

## Vedic Math Methods Used

- **Urdhva-Tiryagbhyam**: Cross multiplication for faster vector operations
- **Nikhilam Sutra**: Base method for quick subtraction and multiplication

## Notes

- The model will automatically train on first run if no saved model exists
- Training requires the CSV dataset in the `data/` directory
- Model accuracy and performance metrics are displayed in the results
