import pandas as pd
import numpy as np
import pickle
import os

# Configuration
INPUT_CSV = r"D:\DS\Artwork price prediction\artworks_augmented.csv"
OUTPUT_CSV = r"D:\DS\Artwork price prediction\artworks_augmented_v2.csv"
MARKET_VALUES_PATH = r"D:\DS\Artwork price prediction\models\market_values.pkl"

def main():
    print("Loading data...")
    if not os.path.exists(INPUT_CSV):
        print(f"File not found: {INPUT_CSV}")
        return
    df = pd.read_csv(INPUT_CSV)
    
    print("Loading Market Analysis Data...")
    if not os.path.exists(MARKET_VALUES_PATH):
        print("Market values not found. Run market_arima.py first.")
        return
        
    with open(MARKET_VALUES_PATH, 'rb') as f:
        market_lookup = pickle.load(f)
        
    # Assign synthetic Sale Year
    # Artworks usually sold 0-50 years after creation, or re-sold recently.
    # We will simulate that these are RECENT auction results (e.g., 2010-2023)
    np.random.seed(42)
    sale_years = np.random.randint(2010, 2024, size=len(df))
    df['sale_year'] = sale_years
    
    # Map Market Value
    # If key missing (rare), use mean
    mean_val = np.mean(list(market_lookup.values()))
    df['market_value'] = df['sale_year'].map(market_lookup).fillna(mean_val)
    
    print(f"Added Market Value features. Mean: {df['market_value'].mean():.2f}")
    
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved v2 augmented data to {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
