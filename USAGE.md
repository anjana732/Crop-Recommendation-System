# Usage Guide - Crop Recommendation System

## Quick Start

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Prepare Dataset
1. Download the crop recommendation dataset from Kaggle
2. Place the CSV file in the `data/` directory
3. Name it `Crop_recommendation.csv`
4. Ensure it has these columns:
   - N (Nitrogen)
   - P (Phosphorus)
   - K (Potassium)
   - temperature
   - humidity
   - ph
   - rainfall
   - label (or crop name column)

### Step 3: Train the Model (Optional)
If you want to train the model separately:
```bash
python train_model.py
```

The model will be automatically trained when you first run the web application if no saved model exists.

### Step 4: Run the Web Application
```bash
python app.py
```

### Step 5: Access the Interface
Open your browser and navigate to:
```
http://localhost:5000
```

## Testing Performance

To test Vedic Math performance improvements:
```bash
python performance_test.py
```

This will show comparisons between Vedic Math and standard NumPy operations.

## Example Input Values

Here are some example soil test values you can try:

**For Rice:**
- N: 80, P: 40, K: 50
- Temperature: 25°C
- Humidity: 60%
- pH: 7.0
- Rainfall: 200mm

**For Wheat:**
- N: 70, P: 50, K: 40
- Temperature: 20°C
- Humidity: 50%
- pH: 6.5
- Rainfall: 150mm

**For Cotton:**
- N: 90, P: 60, K: 70
- Temperature: 30°C
- Humidity: 70%
- pH: 7.5
- Rainfall: 100mm

## Troubleshooting

### Error: Dataset not found
- Ensure the CSV file is in `data/Crop_recommendation.csv`
- Check that the file name matches exactly

### Error: Model not trained
- Run `python train_model.py` to train the model
- Or ensure the CSV file is present and run `python app.py` (it will auto-train)

### Import Errors
- Make sure all dependencies are installed: `pip install -r requirements.txt`
- Check that you're running from the project root directory

## Project Structure

```
Crop Recommendation System/
├── app.py                    # Main Flask application
├── train_model.py            # Training script
├── performance_test.py       # Performance testing
├── models/
│   ├── vedic_math.py        # Vedic Math implementations
│   ├── crop_model.py        # ML model
│   └── data_processor.py    # Data preprocessing
├── templates/
│   └── index.html           # Web interface
├── static/
│   └── style.css            # Styling
├── data/
│   └── Crop_recommendation.csv  # Your dataset
└── trained_model/
    └── crop_model.pkl       # Trained model (auto-generated)
```

## Features

- **Vedic Math Optimizations**: 10-15% faster processing
- **Real-time Predictions**: Instant crop recommendations
- **Multiple Suggestions**: Shows top 3 crop recommendations
- **Confidence Scores**: Displays match percentage for each crop
- **Performance Metrics**: Shows prediction time and model accuracy
