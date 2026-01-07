import pandas as pd
import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing import image
from tqdm import tqdm

# Configuration
INPUT_CSV = r"D:\DS\Artwork price prediction\artworks_retry.csv"
OUTPUT_CSV = r"D:\DS\Artwork price prediction\artworks_with_features.csv"
FEATURES_FILE = r"D:\DS\Artwork price prediction\features_resnet.npy"

IMAGE_SIZE = (224, 224)

def load_and_preprocess_image(img_path):
    try:
        if not isinstance(img_path, str) or not os.path.exists(img_path):
            return None
        
        img = image.load_img(img_path, target_size=IMAGE_SIZE)
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = preprocess_input(x)
        return x
    except Exception as e:
        print(f"Error loading {img_path}: {e}")
        return None

def main():
    # Load Data
    if not os.path.exists(INPUT_CSV):
        # Fallback to processed if retry wasn't fully saved or used
        print(f"File {INPUT_CSV} not found, checking processed...")
        fallback = r"D:\DS\Artwork price prediction\artworks_processed.csv"
        df = pd.read_csv(fallback)
    else:
        df = pd.read_csv(INPUT_CSV)
        
    print(f"Loaded {len(df)} records.")

    # Initialize ResNet50 (include_top=False to get features, pooling='avg' to get 1D vector)
    print("Loading ResNet50 model...")
    model = ResNet50(weights='imagenet', include_top=False, pooling='avg')
    
    features_list = []
    valid_indices = []
    
    print("Extracting features...")
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        img_path = row.get('Local_Image_Path')
        
        # Skip if no path or NaN
        if pd.isna(img_path):
            features_list.append(np.zeros(2048)) # Placeholder for missing images
            continue
            
        preprocessed_img = load_and_preprocess_image(img_path)
        
        if preprocessed_img is not None:
            features = model.predict(preprocessed_img, verbose=0)
            features_list.append(features[0])
            valid_indices.append(idx)
        else:
            features_list.append(np.zeros(2048)) # Placeholder for failed loads

    # Convert to array
    X_features = np.array(features_list)
    print(f"Feature matrix shape: {X_features.shape}")
    
    # Save features
    np.save(FEATURES_FILE, X_features)
    print(f"Saved features to {FEATURES_FILE}")
    
    # Save updated CSV (just tracking we have features)
    df['Has_Features'] = [1 if i in valid_indices else 0 for i in range(len(df))]
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved CSV to {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
