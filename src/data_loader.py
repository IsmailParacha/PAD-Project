import os
import cv2
import numpy as np
from tqdm import tqdm

def load_idiap_data(base_path, mode="train"):
    """
    Load IDIAP dataset simply and clearly.

    Args:
        base_path: Path to IDIAP folder (e.g., "data/IDIAP")
        mode: "train", "dev", or "test"

    Returns:
        X: images array
        y: labels (1=real, 0=spoof)
        users: user IDs
    """
    X, y, users = [], [], []

    # Process real and spoof samples
    for label_name, label_value in [("real", 1), ("spoof", 0)]:

        # Build path: data/IDIAP/cropped/train/real/
        folder_path = os.path.join(base_path, "cropped", mode, label_name)

        if not os.path.exists(folder_path):
            print(f"❌ Not found: {folder_path}")
            continue

        # Go through each user folder (e.g., 001-M, 002-M, ...)
        for user_folder in os.listdir(folder_path):
            user_path = os.path.join(folder_path, user_folder)

            if not os.path.isdir(user_path):
                continue

            # Get user ID from folder name: "001-M" -> 1
            user_id = int(user_folder.split('-')[0])

            # Load all images in this user folder
            for img_file in os.listdir(user_path):
                if not img_file.endswith(('.png', '.bmp', '.jpg')):
                    continue

                # Read image in grayscale
                img_path = os.path.join(user_path, img_file)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

                if img is not None:
                    X.append(img)
                    y.append(label_value)
                    users.append(user_id)

    return np.array(X), np.array(y), np.array(users)


def print_summary(X, y, users):
    """Print simple dataset summary"""
    print("\n" + "="*60)
    print("DATASET SUMMARY")
    print("="*60)

    if len(X) == 0:
        print("❌ No images loaded!")
        return

    print(f"Total images: {len(X)}")
    print(f"Image shape: {X[0].shape}")
    print(f"Total users: {len(np.unique(users))}")

    n_real = np.sum(y == 1)
    n_spoof = np.sum(y == 0)
    print(f"\nReal samples:  {n_real}")
    print(f"Spoof samples: {n_spoof}")

    print(f"\nSamples per user:")
    for user_id in sorted(np.unique(users)):
        user_mask = (users == user_id)
        n_real_user = np.sum(y[user_mask] == 1)
        n_spoof_user = np.sum(y[user_mask] == 0)
        print(f"  User {user_id:3d}: Real={n_real_user:3d}, Spoof={n_spoof_user:3d}")

    print("="*60)


def preprocess_images(X, target_size=(224, 224), to_rgb=True):
    """
    Preprocess images for pre-trained CNNs.

    Args:
        X: numpy array of images (H x W) or (H x W x C)
        target_size: desired size for CNN input (height, width)
        to_rgb: convert grayscale to 3 channels if True

    Returns:
        X_processed: numpy array of preprocessed images ready for CNN
    """
    X_processed = []

    for img in tqdm(X, desc="Preprocessing images"):
        # Resize image
        img_resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)

        # Convert grayscale to RGB if needed
        if to_rgb and len(img_resized.shape) == 2:
            img_resized = cv2.cvtColor(img_resized, cv2.COLOR_GRAY2RGB)

        # Normalize pixel values to [0, 1]
        img_resized = img_resized.astype(np.float32) / 255.0

        X_processed.append(img_resized)

    return np.array(X_processed)


if __name__ == "__main__":
    # Set your data path
    DATA_PATH = "data/IDIAP"

    if not os.path.exists(DATA_PATH):
        DATA_PATH = "../data/IDIAP"

    if not os.path.exists(DATA_PATH):
        print("❌ Cannot find IDIAP folder! Please set DATA_PATH correctly.")
        exit(1)

    print(f"Loading from: {DATA_PATH}")

    # Load train data
    X, y, users = load_idiap_data(DATA_PATH, mode="train")

    # Print summary before preprocessing
    print_summary(X, y, users)

    # Show some original image stats
    if len(X) > 0:
        print("\nBefore preprocessing:")
        print(f"  Sample image shape: {X[0].shape}")
        print(f"  Pixel range: min={X[0].min()}, max={X[0].max()}")

    # Preprocess images
    X_preprocessed = preprocess_images(X, target_size=(224, 224), to_rgb=True)

    # Show stats after preprocessing
    if len(X_preprocessed) > 0:
        print("\nAfter preprocessing:")
        print(f"  Sample image shape: {X_preprocessed[0].shape}")
        print(f"  Pixel range: min={X_preprocessed.min():.3f}, max={X_preprocessed.max():.3f}")
