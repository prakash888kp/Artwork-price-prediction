import pandas as pd
import requests
import os
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

PROCESSED_CSV = r"D:\DS\Artwork price prediction\artworks_processed.csv"
IMAGES_DIR = r"D:\DS\Artwork price prediction\images"
RETRY_CSV = r"D:\DS\Artwork price prediction\artworks_retry.csv"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
}

def download_image(args):
    index, url = args
    if not isinstance(url, str) or not url.startswith('http'):
        return index, None, f"Invalid URL: {url}"
    
    try:
        ext = os.path.splitext(url)[1]
        if not ext:
            ext = '.jpg'
        ext = ext.split('?')[0]
        
        filename = f"artwork_{index}{ext}"
        filepath = os.path.join(IMAGES_DIR, filename)

        # Check if already exists (success from before?)
        # But we only retry failures, so likely not there unless manual intervention
        if os.path.exists(filepath) and os.path.getsize(filepath) > 0:
             return index, filepath, "Exists"

        response = requests.get(url, headers=HEADERS, stream=True, timeout=15)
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
    print("Loading processed CSV...")
    df = pd.read_csv(PROCESSED_CSV)
    
    # Check if row 0 is the old header
    # If the 'Image_URL' in row 0 is 'image_url' (literal), drop it
    if str(df.iloc[0]['Image_URL']).lower() == 'image_url':
        print("Dropping repeated header row...")
        df = df.drop(0).reset_index(drop=True)

    # Identify failures
    # We assume empty Local_Image_Path means failure
    failed_mask = df['Local_Image_Path'].isna()
    failed_indices = df[failed_mask].index
    
    print(f"Found {len(failed_indices)} rows without local images.")
    
    if len(failed_indices) == 0:
        print("No retries needed.")
        return

    retry_tasks = []
    for idx in failed_indices:
        url = df.loc[idx, 'Image_URL']
        retry_tasks.append((idx, url))

    print(f"Retrying {len(retry_tasks)} downloads with User-Agent...")
    
    results = []
    with ThreadPoolExecutor(max_workers=5) as executor:
        for result in tqdm(executor.map(download_image, retry_tasks), total=len(retry_tasks)):
            results.append(result)

    success_count = 0
    fail_detail = []
    
    for index, filepath, status in results:
        if filepath:
            df.at[index, 'Local_Image_Path'] = filepath
            success_count += 1
        else:
            fail_detail.append((index, status))
            
    print(f"Retry Complete. Success: {success_count}, Still Failed: {len(retry_tasks) - success_count}")
    
    if fail_detail:
        print("\nSample failures:")
        for i, (idx, reason) in enumerate(fail_detail[:10]):
            url = df.loc[idx, 'Image_URL']
            print(f"ID {idx}: {reason} | URL: {url}")

    df.to_csv(RETRY_CSV, index=False)
    print(f"Saved update to {RETRY_CSV}")

if __name__ == "__main__":
    main()
