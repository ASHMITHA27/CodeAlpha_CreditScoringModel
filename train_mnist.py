import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical

def build_cnn_model(num_classes):
    model = models.Sequential([
        layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
        layers.MaxPooling2D((2,2)),

        layers.Conv2D(64, (3,3), activation='relu'),
        layers.MaxPooling2D((2,2)),

        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def main():
    print("Loading MNIST dataset...")
    (X_train, y_train), (X_test, y_test) = mnist.load_data()

    X_train = X_train.astype("float32") / 255.0
    X_test  = X_test.astype("float32") / 255.0

    X_train = np.expand_dims(X_train, axis=-1)   # (N,28,28,1)
    X_test  = np.expand_dims(X_test, axis=-1)

    y_train = to_categorical(y_train, 10)
    y_test  = to_categorical(y_test, 10)

    model = build_cnn_model(num_classes=10)

    print("Training model...")
    model.fit(X_train, y_train, epochs=5, batch_size=64, validation_split=0.1)

    print("Evaluating model...")
    loss, acc = model.evaluate(X_test, y_test)
    print(f"Test Accuracy: {acc:.4f}")

    model.save("mnist_cnn_model.h5")
    print("✅ Model saved as mnist_cnn_model.h5")

if __name__ == "__main__":
    main()
