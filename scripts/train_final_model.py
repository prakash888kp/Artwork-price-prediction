import pandas as pd
import numpy as np
import xgboost as xgb
import pickle
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# Configuration
CSV_PATH = r"D:\DS\Artwork price prediction\artworks_augmented_v2.csv"
FEATURES_PATH = r"D:\DS\Artwork price prediction\features_resnet.npy"
MODEL_DIR = r"D:\DS\Artwork price prediction\models"
import os
if not os.path.exists(MODEL_DIR): os.makedirs(MODEL_DIR)

def main():
    print("Loading augmented data (v2)...")
    df = pd.read_csv(CSV_PATH)
    image_features = np.load(FEATURES_PATH)
    
    # Filter valid data
    valid_mask = (df['clean_price'].notna()) & (df['has_features'] == 1)
    clean_df = df[valid_mask].copy()
    valid_indices = clean_df.index
    
    print(f"Training on {len(clean_df)} valid samples.")
    
    # 1. Feature Preparation
    
    # A. Image Features (PCA)
    X_img = image_features[valid_indices]
    pca = PCA(n_components=50)
    X_img_pca = pca.fit_transform(X_img)
    joblib.dump(pca, os.path.join(MODEL_DIR, "pca.pkl"))
    
    # B. Categorical (Medium)
    clean_df['medium_cat'] = clean_df['medium_cat'].fillna('Other')
    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    X_medium = encoder.fit_transform(clean_df[['medium_cat']])
    joblib.dump(encoder, os.path.join(MODEL_DIR, "encoder.pkl"))
    
    # C. Numerical (Year, Dimensions, Provenance, Market)
    # Added: sale_year, market_value
    num_cols = ['year', 'height_cm', 'width_cm', 'provenance_score', 
                'exhibition_count', 'market_momentum', 'artist_reputation', 
                'sale_year', 'market_value']
                
    # Fill missing just in case
    clean_df[num_cols] = clean_df[num_cols].fillna(clean_df[num_cols].mean())
    X_num = clean_df[num_cols].values
    
    scaler = StandardScaler()
    X_num_scaled = scaler.fit_transform(X_num)
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    
    # Combine
    X = np.hstack([X_img_pca, X_medium, X_num_scaled])
    y = clean_df['clean_price'].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
    
    # 2. Model Training
    
    print("Training Random Forest...")
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    joblib.dump(rf, os.path.join(MODEL_DIR, "rf_model.pkl"))
    
    print("Training XGBoost...")
    xg = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100, learning_rate=0.05)
    xg.fit(X_train, y_train)
    xg.save_model(os.path.join(MODEL_DIR, "xgb_model.json"))
    
    print("Training Neural Network...")
    model = Sequential([
        Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
        Dropout(0.2),
        Dense(64, activation='relu'),
        Dense(32, activation='relu'),
        Dense(1) # Linear output for regression
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    model.fit(X_train, y_train, epochs=50, batch_size=8, verbose=0)
    model.save(os.path.join(MODEL_DIR, "nn_model.keras"))
    
    # 3. Evaluation
    y_pred_rf = rf.predict(X_test)
    y_pred_xg = xg.predict(X_test)
    y_pred_nn = model.predict(X_test).flatten()
    
    y_pred_ens = (y_pred_rf + y_pred_xg + y_pred_nn) / 3
    
    print("\n--- Evaluation (RMSE) ---")
    print(f"Random Forest: ${np.sqrt(mean_squared_error(y_test, y_pred_rf)):,.0f}")
    print(f"XGBoost:       ${np.sqrt(mean_squared_error(y_test, y_pred_xg)):,.0f}")
    print(f"Neural Net:    ${np.sqrt(mean_squared_error(y_test, y_pred_nn)):,.0f}")
    print(f"Ensemble:      ${np.sqrt(mean_squared_error(y_test, y_pred_ens)):,.0f}")
    
    print("\nTraining complete. Models saved.")

if __name__ == "__main__":
    main()
