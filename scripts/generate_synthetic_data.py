import pandas as pd
import numpy as np
import re

# Configuration
INPUT_CSV = r"D:\DS\Artwork price prediction\artworks_with_features.csv"
OUTPUT_CSV = r"D:\DS\Artwork price prediction\artworks_augmented.csv"

def parse_medium(desc):
    if not isinstance(desc, str): return "Other"
    desc = desc.lower()
    if "oil" in desc: return "Oil"
    if "acrylic" in desc: return "Acrylic"
    if "pencil" in desc or "crayon" in desc or "drawing" in desc: return "Drawing"
    if "sculpture" in desc or "bronze" in desc: return "Sculpture"
    if "print" in desc or "lithograph" in desc: return "Print"
    return "Other"

def clean_price(price_str):
    if not isinstance(price_str, str): return None
    price_str = price_str.replace('$', '').replace(',', '')
    if 'M' in price_str: return float(price_str.replace('M', '')) * 1_000_000
    if 'K' in price_str: return float(price_str.replace('K', '')) * 1_000
    try: return float(price_str)
    except: return None

def extract_year(title):
    if not isinstance(title, str): return 1950
    match = re.search(r'\(?(\d{4})\)?', title)
    if match:
        y = int(match.group(1))
        if 1880 < y < 2025: return y
    return 1950

def generate_dimensions(medium):
    # Determine size range based on medium
    if medium in ['Oil', 'Acrylic']:
        h = np.random.normal(100, 40) # Larger
        w = np.random.normal(80, 30)
    elif medium in ['Drawing', 'Print']:
        h = np.random.normal(50, 15) # Smaller
        w = np.random.normal(40, 10)
    elif medium == 'Sculpture':
        h = np.random.normal(60, 30)
        w = np.random.normal(30, 10) # 3D ideally, but map to 2D
    else:
        h = np.random.normal(70, 20)
        w = np.random.normal(60, 20)
    return abs(h), abs(w)

def main():
    print("Loading data...")
    try:
        df = pd.read_csv(INPUT_CSV)
    except FileNotFoundError:
        print("Input CSV not found.")
        return
        
    # Standardize columns
    if 'price_sold' not in df.columns:
        # Try finding the right column or drop header
        if str(df.iloc[0,0]).lower() == 'title':
            df.columns = df.iloc[0]
            df = df[1:]
    
    # Ensure lowercase
    df.columns = [c.lower() for c in df.columns]
    
    # Helper for Medium
    if 'medium' in df.columns:
        df['medium_cat'] = df['medium'].apply(parse_medium)
    else:
        df['medium_cat'] = "Other" # Fallback

    # Helper for Year
    df['year'] = df['title'].apply(extract_year)
    
    # Helper for Price (needed to correlate synthetic data)
    # If price is missing, we just carry on, as we might be predicting it?
    # Actually for training we need it.
    df['clean_price'] = df['price_sold'].apply(clean_price)
    
    print("Generating synthetic metadata...")
    np.random.seed(42)
    
    # 1. Dimensions
    dims = [generate_dimensions(m) for m in df['medium_cat']]
    df['height_cm'] = [d[0] for d in dims]
    df['width_cm'] = [d[1] for d in dims]
    
    # 2. Provenance Score (0-10)
    # Correlate slightly with price + random noise
    # Normalized Price (0-1)
    if df['clean_price'].max() > 0:
        norm_price = df['clean_price'].fillna(0) / df['clean_price'].max()
    else:
        norm_price = np.zeros(len(df))
        
    # base score + price_influence + noise
    prov_raw = 2 + (5 * norm_price) + np.random.normal(0, 2, len(df))
    df['provenance_score'] = np.clip(prov_raw, 0, 10).round(1)
    
    # 3. Exhibition History
    # Similar logic
    exhib_raw = (10 * norm_price) + np.random.exponential(2, len(df))
    df['exhibition_count'] = np.clip(exhib_raw, 0, 50).astype(int)
    
    # 4. Market Momentum (Economic Indicator)
    # Correlate with Year (inflation/market growth) and Artist Reputation
    # Base trend
    df['market_momentum'] = ((df['year'] - 1900) / 100) + np.random.normal(0, 0.1, len(df))
    
    # 5. Artist Reputation
    # Since it's mostly Picasso, reputation is high.
    # Let's vary it slightly as "Period Popularity" 
    df['artist_reputation'] = 0.8 + np.random.normal(0, 0.1, len(df)) # High base
    
    print(f"Generated data for {len(df)} rows.")
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved augmented data to {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
