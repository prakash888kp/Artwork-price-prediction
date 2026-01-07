import pandas as pd
import requests
import os
import time
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

# Configuration
CSV_PATH = r"D:\DS\Artwork price prediction\artworks_piccaso4.csv"
IMAGES_DIR = r"D:\DS\Artwork price prediction\images"
OUTPUT_CSV_PATH = r"D:\DS\Artwork price prediction\artworks_processed.csv"
MAX_WORKERS = 10  # Parallel downloads

def download_image(args):
    index, url = args
    if not isinstance(url, str) or not url.startswith('http'):
        return index, None, "Invalid URL"
    
    try:
        # Create a safe filename
        ext = os.path.splitext(url)[1]
        if not ext:
            ext = '.jpg' # Default to jpg if unknown
        # Remove query parameters from extension if present
        ext = ext.split('?')[0]
        
        filename = f"artwork_{index}{ext}"
        filepath = os.path.join(IMAGES_DIR, filename)
        
        if os.path.exists(filepath):
             return index, filepath, "Exists"

        response = requests.get(url, stream=True, timeout=10)
        if response.status_code == 200:
            with open(filepath, 'wb') as f:
                for chunk in response.iter_content(1024):
                    f.write(chunk)
            return index, filepath, "Success"
        else:
            return index, None, f"Status {response.status_code}"
    except Exception as e:
        return index, None, str(e)

def main():
    # Create images directory
    if not os.path.exists(IMAGES_DIR):
        os.makedirs(IMAGES_DIR)
        print(f"Created directory: {IMAGES_DIR}")

    # Load CSV (No header based on inspection)
    # We will assign column names for easier handling, though we might guess them
    # Based on: Title, Artist, Medium, Price1, Price2, Ratio, Years, URL1, Bool, ImageURL
    column_names = [
        'Title', 'Artist', 'Medium', 'Price_Start', 'Price_Sold', 
        'Validation_Ratio', 'Holding_Period', 'Masterworks_URL', 'Verified', 'Image_URL'
    ]
    
    try:
        df = pd.read_csv(CSV_PATH, header=None, names=column_names)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        # Fallback if column count mismatch
        print("Attempting to read with default settings...")
        df = pd.read_csv(CSV_PATH, header=None)
        # Assuming last column is Image URL
        df.rename(columns={df.columns[-1]: 'Image_URL'}, inplace=True)

    print(f"Found {len(df)} artworks.")
    
    # Prepare download list
    download_tasks = []
    for index, row in df.iterrows():
        url = row['Image_URL']
        download_tasks.append((index, url))
    
    print("Starting downloads...")
    results = []
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for result in tqdm(executor.map(download_image, download_tasks), total=len(download_tasks)):
            results.append(result)
            
    # Process results
    success_count = 0
    fail_count = 0
    
    local_paths = {}
    for index, filepath, status in results:
        if filepath:
            local_paths[index] = filepath
            success_count += 1
        else:
            local_paths[index] = None
            fail_count += 1
            # print(f"Failed ID {index}: {status}") # Optional: detailed logging

    print(f"Download complete. Success: {success_count}, Failed: {fail_count}")

    # Add local path to dataframe
    df['Local_Image_Path'] = df.index.map(local_paths)
    
    # Save updated CSV
    df.to_csv(OUTPUT_CSV_PATH, index=False)
    print(f"Saved processed CSV to {OUTPUT_CSV_PATH}")

if __name__ == "__main__":
    main()
