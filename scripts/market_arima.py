import pandas as pd
import numpy as np
import pickle
import os
from statsmodels.tsa.arima.model import ARIMA
import warnings
warnings.filterwarnings("ignore")

MODEL_DIR = r"D:\DS\Artwork price prediction\models"
if not os.path.exists(MODEL_DIR): os.makedirs(MODEL_DIR)
MARKET_DATA_PATH = r"D:\DS\Artwork price prediction\market_index.csv"
MARKET_MODEL_PATH = os.path.join(MODEL_DIR, "arima_model.pkl")
MARKET_VALUES_PATH = os.path.join(MODEL_DIR, "market_values.pkl")

def main():
    print("Generating Synthetic Market Index (1990-2025)...")
    np.random.seed(101)
    years = np.arange(1990, 2026)
    
    # Simulate a drift + shock process (Art market is volatile but generally upward)
    values = [100.0] # Base index
    for i in range(1, len(years)):
        prev = values[-1]
        drift = 1.05 # 5% annual growth trend
        shock = np.random.normal(0, 5) # Random volatility
        values.append(prev * drift + shock)
    
    df_market = pd.DataFrame({'year': years, 'market_index': values})
    df_market.to_csv(MARKET_DATA_PATH, index=False)
    print(f"Saved market data to {MARKET_DATA_PATH}")
    
    # Train ARIMA Model
    # We want to model the series to predict/smooth trends
    print("Training ARIMA(1,1,1) Model...")
    
    # Coerce to float just in case
    series = df_market['market_index'].astype(float)
    
    # ARIMA(p,d,q)
    model = ARIMA(series, order=(1,1,1))
    model_fit = model.fit()
    
    print(model_fit.summary().tables[1])
    
    # Save parameters/results (Pickling full ARIMA results can be large/complex, 
    # for this purpose we mainly need the mapping of Year -> Index Value)
    
    # Create a lookup for our feature enhancement
    market_lookup = dict(zip(df_market['year'], df_market['market_index']))
    
    with open(MARKET_VALUES_PATH, 'wb') as f:
        pickle.dump(market_lookup, f)
        
    with open(MARKET_MODEL_PATH, 'wb') as f:
        pickle.dump(model_fit, f)
        
    print("Market Analysis complete. Models saved.")

if __name__ == "__main__":
    main()
