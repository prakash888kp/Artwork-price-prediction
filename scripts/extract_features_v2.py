import pandas as pd
import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing import image

# Configuration
INPUT_CSV = r"D:\DS\Artwork price prediction\artworks_retry.csv"
OUTPUT_CSV = r"D:\DS\Artwork price prediction\artworks_with_features.csv"
FEATURES_FILE = r"D:\DS\Artwork price prediction\features_resnet.npy"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

def load_image_batch(paths):
    batch_imgs = []
    valid_mask = []
    for p in paths:
        try:
            if isinstance(p, str) and os.path.exists(p):
                img = image.load_img(p, target_size=IMAGE_SIZE)
                x = image.img_to_array(img)
                x = preprocess_input(x)
                batch_imgs.append(x)
                valid_mask.append(True)
            else:
                # Placeholder for invalid
                batch_imgs.append(np.zeros((224, 224, 3)))
                valid_mask.append(False)
        except:
            batch_imgs.append(np.zeros((224, 224, 3)))
            valid_mask.append(False)
    return np.array(batch_imgs), valid_mask

def main():
    print("Initializing...")
    if os.path.exists(INPUT_CSV):
        df = pd.read_csv(INPUT_CSV)
    else:
        df = pd.read_csv(r"D:\DS\Artwork price prediction\artworks_processed.csv")
    
    print(f"Loaded {len(df)} rows.")

    # Model
    model = ResNet50(weights='imagenet', include_top=False, pooling='avg')
    print("Model loaded.")

    paths = df['Local_Image_Path'].tolist()
    all_features = []
    valid_flags = []
    
    # Process in batches
    for i in range(0, len(paths), BATCH_SIZE):
        batch_paths = paths[i : i+BATCH_SIZE]
        print(f"Processing batch {i}/{len(paths)}...")
        
        batch_imgs, batch_mask = load_image_batch(batch_paths)
        
        if len(batch_imgs) > 0:
            features = model.predict(batch_imgs, verbose=0)
            
            # Zero out invalid ones
            for j, is_valid in enumerate(batch_mask):
                if not is_valid:
                    features[j] = np.zeros(2048)
                valid_flags.append(is_valid)
            
            all_features.append(features)
        
    if all_features:
        final_features = np.vstack(all_features)
    else:
        final_features = np.zeros((0, 2048))
        
    print(f"Features shape: {final_features.shape}")
    
    np.save(FEATURES_FILE, final_features)
    df['has_features'] = [1 if v else 0 for v in valid_flags]
    df.to_csv(OUTPUT_CSV, index=False)
    print("Done.")

if __name__ == "__main__":
    main()
