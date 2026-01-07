import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
import re

# Configuration
CSV_PATH = r"D:\DS\Artwork price prediction\artworks_with_features.csv"
FEATURES_PATH = r"D:\DS\Artwork price prediction\features_resnet.npy"

def clean_price(price_str):
    if not isinstance(price_str, str):
        return None
    price_str = price_str.replace('$', '').replace(',', '')
    if 'M' in price_str:
        return float(price_str.replace('M', '')) * 1_000_000
    if 'K' in price_str:
        return float(price_str.replace('K', '')) * 1_000
    try:
        return float(price_str)
    except:
        return None

def parse_medium(desc):
    if not isinstance(desc, str):
        return "Unknown"
    desc = desc.lower()
    if "oil" in desc: return "Oil"
    if "acrylic" in desc: return "Acrylic"
    if "pencil" in desc or "crayon" in desc or "drawing" in desc: return "Drawing/Paper"
    if "sculpture" in desc or "bronze" in desc: return "Sculpture"
    if "print" in desc or "lithograph" in desc: return "Print"
    return "Other"

def main():
    print("Loading data...")
    try:
        df = pd.read_csv(CSV_PATH)
        # Check for header issue again (if my feature script propagated it)
        if 'title' not in df.columns and 'Title' not in df.columns:
            # Maybe the header is in the first row?
             if str(df.iloc[0,0]).lower() == 'title':
                 new_header = df.iloc[0]
                 df = df[1:]
                 df.columns = new_header
    except FileNotFoundError:
        print("CSV not found. Ensure feature extraction is complete.")
        return

    # Normalize column names
    df.columns = [c.lower() for c in df.columns]
    
    # Check if 'has_features' exists
    if 'has_features' not in df.columns:
        print("Feature extraction flag missing. Proceeding with caution.")
        df['has_features'] = 1 # Assume all valid rows in npy correspond to df rows
    
    # Load Image Features
    try:
        image_features = np.load(FEATURES_PATH)
        print(f"Loaded image features: {image_features.shape}")
    except FileNotFoundError:
        print("Image features file not found.")
        return

    # Filter valid data (must have image features and price)
    # Filter valid data (must have image features and price)
    # The column in processed csv is 'price_sold' (from my manual naming)
    # But row 0 might be original header if I loaded it that way
    
    if 'price_sold' not in df.columns:
        # Try to find it
        print(f"Columns: {df.columns}")
        return

    # Remove the original header row if it exists as data
    df = df[df['price_sold'] != 'sale_price']
    
    df['target_price'] = df['price_sold'].apply(clean_price)
    
    valid_mask = (df['target_price'].notna()) & (df['has_features'] == 1)
    
    clean_df = df[valid_mask].copy()
    valid_indices = clean_df.index
    
    if len(clean_df) < 10:
        print("Not enough valid data points for training.")
        return

    print(f"Training with {len(clean_df)} samples.")
    
    # Prepare X (Features) and y (Target)
    # We need to map valid_indices back to image_features array
    # image_features corresponds to ALL rows in the CSV (including invalid ones where we put zeros)
    # So we can just index it
    X_img = image_features[valid_indices]
    
    # Reduce dimensionality of image features
    pca = PCA(n_components=50)
    X_img_pca = pca.fit_transform(X_img)
    print(f"PCA reduced image features to {X_img_pca.shape[1]} dims.")
    
    # Metadata Features
    # Column 'medium' was assigned to 'description' in my manual mapping? 
    # Let's check: 'Title', 'Artist', 'Medium'
    # So column is 'medium'.
    if 'medium' in df.columns:
        clean_df['medium_cat'] = clean_df['medium'].apply(parse_medium)
    else:
        # Fallback if I messed up mapping
        clean_df['medium_cat'] = "Unknown"

    # Extract Year from Title with regex (e.g. "Title (1941)" or just "1941" in title)
    def extract_year(title):
        if not isinstance(title, str): return 1950 # Median
        match = re.search(r'\(?(\d{4})\)?', title)
        if match:
            y = int(match.group(1))
            if 1880 < y < 2025: return y
        return 1950
        
    clean_df['year'] = clean_df['title'].apply(extract_year)

    # OneHot Encode Medium
    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    X_medium = encoder.fit_transform(clean_df[['medium_cat']])
    
    # Year Feature
    X_year = clean_df[['year']].values
    
    # Combine Features
    # using Image + Medium + Year
    X = np.hstack([X_img_pca, X_medium, X_year])
    y = clean_df['target_price'].values

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Model 1: Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    
    # Model 2: XGBoost
    xg = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100, learning_rate=0.1)
    xg.fit(X_train, y_train)
    y_pred_xg = xg.predict(X_test)
    
    # Evaluation
    def eval_metrics(y_true, y_pred, name):
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mape = mean_absolute_percentage_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        print(f"--- {name} ---")
        print(f"RMSE: ${rmse:,.2f}")
        print(f"MAPE: {mape:.2%}")
        print(f"R2: {r2:.4f}")
        return rmse, mape

    print("\nResults:")
    eval_metrics(y_test, y_pred_rf, "Random Forest")
    eval_metrics(y_test, y_pred_xg, "XGBoost")
    
    # Ensemble (Average)
    y_pred_ens = (y_pred_rf + y_pred_xg) / 2
    eval_metrics(y_test, y_pred_ens, "Ensemble (RF+XGB)")

    # Baseline (Mean)
    y_base = np.full_like(y_test, np.mean(y_train))
    eval_metrics(y_test, y_base, "Baseline (Mean)")

if __name__ == "__main__":
    main()
