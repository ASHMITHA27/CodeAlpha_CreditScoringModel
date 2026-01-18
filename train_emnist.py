import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow.keras import layers, models

def build_cnn_model(num_classes):
    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),   # better than input_shape in Conv2D

        layers.Conv2D(32, (3,3), activation='relu'),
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
        loss='sparse_categorical_crossentropy',   
        metrics=['accuracy']
    )
    return model

def main():
    print("✅ Loading EMNIST Balanced from TensorFlow Datasets...")

    ds_train, ds_test = tfds.load(
        "emnist/balanced",
        split=["train", "test"],
        as_supervised=True
    )

    def preprocess(image, label):
        image = tf.cast(image, tf.float32) / 255.0
        image = tf.expand_dims(image, axis=-1)  # (28,28,1)
        return image, label

    ds_train = ds_train.map(preprocess).batch(128).prefetch(tf.data.AUTOTUNE)
    ds_test = ds_test.map(preprocess).batch(128).prefetch(tf.data.AUTOTUNE)

    num_classes = 47
    model = build_cnn_model(num_classes)

    print("✅ Training EMNIST CNN model...")
    model.fit(ds_train, epochs=8, validation_data=ds_test)

    print("✅ Saving model...")
    model.save("emnist_cnn_model.h5")
    print("✅ Model saved as emnist_cnn_model.h5")

if __name__ == "__main__":
    main()
