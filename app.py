from flask import Flask, request, jsonify, render_template
import numpy as np
import pandas as pd
import joblib
import pickle
import xgboost as xgb
import tensorflow as tf
from tensorflow.keras.models import load_model, Sequential
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
import os

app = Flask(__name__)

# Load Models
MODEL_DIR = r"D:\DS\Artwork price prediction\models"

print("Loading models...")
pca = joblib.load(os.path.join(MODEL_DIR, "pca.pkl"))
encoder = joblib.load(os.path.join(MODEL_DIR, "encoder.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
rf_model = joblib.load(os.path.join(MODEL_DIR, "rf_model.pkl"))

xgb_model = xgb.XGBRegressor()
xgb_model.load_model(os.path.join(MODEL_DIR, "xgb_model.json"))

nn_model = load_model(os.path.join(MODEL_DIR, "nn_model.keras"))

# Load Market Values
MARKET_VALUES_PATH = os.path.join(MODEL_DIR, "market_values.pkl")
with open(MARKET_VALUES_PATH, 'rb') as f:
     market_lookup = pickle.load(f)
     
# Feature Extractor
cnn_model = ResNet50(weights='imagenet', include_top=False, pooling='avg')

def process_features(img_path, medium, year, height, width, prov, exhib, momentum, rep, sale_year):
    # 1. Image
    if img_path and os.path.exists(img_path):
        img = image.load_img(img_path, target_size=(224, 224))
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = preprocess_input(x)
        features = cnn_model.predict(x, verbose=0)
    else:
        features = np.zeros((1, 2048))
        
    img_pca = pca.transform(features)
    
    # 2. Medium
    med_df = pd.DataFrame([[medium]], columns=['medium_cat'])
    med_enc = encoder.transform(med_df)
    
    # 3. Numeric
    # Lookup market value
    market_val = market_lookup.get(sale_year, np.mean(list(market_lookup.values())))
    
    num_data = np.array([[year, height, width, prov, exhib, momentum, rep, sale_year, market_val]])
    num_scaled = scaler.transform(num_data)
    
    # Combine
    X = np.hstack([img_pca, med_enc, num_scaled])
    return X

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        # Inputs
        medium = data.get('medium', 'Oil')
        year = float(data.get('year', 1950))
        height = float(data.get('height', 100))
        width = float(data.get('width', 100))
        prov = float(data.get('provenance', 5))
        exhib = float(data.get('exhibition', 10))
        momentum = float(data.get('momentum', 0))
        rep = float(data.get('reputation', 0.8))
        sale_year = int(data.get('sale_year', 2024))
        
        img_path = None 
        
        X = process_features(img_path, medium, year, height, width, prov, exhib, momentum, rep, sale_year)
        
        # Predict
        pred_rf = rf_model.predict(X)[0]
        pred_xg = xgb_model.predict(X)[0]
        pred_nn = nn_model.predict(X).flatten()[0]
        
        pred_ens = (pred_rf + pred_xg + pred_nn) / 3
        
        return jsonify({
            'status': 'success',
            'prediction': f"${pred_ens:,.2f}",
            'breakdown': {
                'Random Forest': f"${pred_rf:,.2f}",
                'XGBoost': f"${pred_xg:,.2f}",
                'Neural Network': f"${pred_nn:,.2f}"
            },
            'market_context': f"Sale Year {sale_year} (Index: {market_lookup.get(sale_year, 'N/A'):.1f})"
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

if __name__ == '__main__':
    app.run(debug=True, port=5000, use_reloader=False)
