"""
STEP 2: Extract features using pre-trained deep learning models
Uses ResNet50 for transfer learning
"""

import numpy as np
import pickle
import os
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing import image
from tqdm import tqdm
from step1_load_datasets import DatasetLoader

class FeatureExtractor:
    """Extract features using ResNet50"""
    
    def __init__(self):
        print("Loading ResNet50 model...")
        self.model = ResNet50(
            weights='imagenet',
            include_top=False,  # Remove classification layer
            pooling='avg'       # Global average pooling
        )
        print(f"✓ Model loaded! Output features: {self.model.output_shape[1]}")
    
    def preprocess_image(self, img, target_size=(224, 224)):
        """Resize and preprocess image for ResNet50"""
        # Resize
        img_resized = image.img_to_array(
            image.array_to_img(img).resize(target_size)
        )
        # Preprocess for ResNet50
        img_processed = preprocess_input(img_resized)
        return img_processed
    
    def extract_features(self, images, batch_size=32):
        """Extract features from images"""
        print(f"Extracting features from {len(images)} images...")
        
        features = []
        
        for i in tqdm(range(0, len(images), batch_size)):
            batch = images[i:i+batch_size]
            
            # Preprocess batch
            batch_processed = np.array([
                self.preprocess_image(img) for img in batch
            ])
            
            # Extract features
            batch_features = self.model.predict(batch_processed, verbose=0)
            features.append(batch_features)
        
        features = np.vstack(features)
        print(f"✓ Extracted features shape: {features.shape}")
        return features


def save_features(dataset_name, features, labels, users, save_dir="features"):
    """Save extracted features"""
    os.makedirs(save_dir, exist_ok=True)
    
    data = {
        'features': features,
        'labels': labels,
        'users': users,
        'dataset': dataset_name
    }
    
    filepath = os.path.join(save_dir, f"{dataset_name}_features.pkl")
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)
    
    print(f"✓ Saved to {filepath}")


def load_features(dataset_name, load_dir="features"):
    """Load previously extracted features"""
    filepath = os.path.join(load_dir, f"{dataset_name}_features.pkl")
    
    if not os.path.exists(filepath):
        return None
    
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    
    print(f"✓ Loaded from {filepath}")
    return data


if __name__ == "__main__":
    
    print("="*60)
    print("STEP 2: FEATURE EXTRACTION")
    print("="*60)
    
    # Load datasets
    loader = DatasetLoader(base_path="data")
    datasets = loader.load_all()
    
    if len(datasets) == 0:
        print("\n❌ No datasets found! Run step1_load_datasets.py first.")
        exit(1)
    
    # Extract features for each dataset
    extractor = FeatureExtractor()
    
    for name, data in datasets.items():
        print(f"\n{'='*60}")
        print(f"Processing {name}")
        print('='*60)
        
        # Check if features already exist
        existing = load_features(name)
        if existing is not None:
            print("Features already exist. Skip? (y/n)")
            # For automation, we'll re-extract. Comment out to skip.
            pass
        
        # Extract features
        features = extractor.extract_features(data['X'])
        
        # Save features
        save_features(name, features, data['y'], data['users'])
    
    print("\n✅ STEP 2 COMPLETE!")
    print("Features extracted and saved.")
    print("\nNext: Run step3_create_folds.py")