import numpy as np
import cv2

def preprocess_image(image_path):
    """
    Converts image to 28x28 grayscale, normalizes and reshapes for CNN.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Image not found or unable to read image.")

    img = cv2.resize(img, (28, 28))

    # Invert if background is white (common)
    if np.mean(img) > 127:
        img = 255 - img

    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=-1)      # (28,28,1)
    img = np.expand_dims(img, axis=0)       # (1,28,28,1)
    return img
