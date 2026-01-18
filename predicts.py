import tensorflow as tf
import numpy as np
from utils import preprocess_image

# EMNIST Balanced classes (47)
# We can map class index -> character using TFDS info
EMNIST_BALANCED_MAP = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"

def main():
    print("Choose model:\n1. MNIST (digits)\n2. EMNIST (characters)")
    choice = input("Enter 1 or 2: ").strip()

    img_path = input("Enter image path (example: test.png): ").strip()
    img = preprocess_image(img_path)

    if choice == "1":
        model = tf.keras.models.load_model("mnist_cnn_model.h5")
        preds = model.predict(img)
        result = int(np.argmax(preds))
        print("✅ Predicted Digit:", result)

    elif choice == "2":
        model = tf.keras.models.load_model("emnist_cnn_model.h5")
        preds = model.predict(img)
        result = int(np.argmax(preds))

        # Print class index
        print("✅ Predicted EMNIST Class Index:", result)

        # Print character (if mapping length matches 47)
        if len(EMNIST_BALANCED_MAP) == 47:
            print("✅ Predicted Character:", EMNIST_BALANCED_MAP[result])

    else:
        print("❌ Invalid choice (Enter 1 or 2 only)")

if __name__ == "__main__":
    main()
