# codeAlpha-Task-Handwritten-Character-Recognition-
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout


def build_model():

    model = Sequential()

    model.add(
        Conv2D(
            32,
            (3,3),
            activation='relu',
            input_shape=(28,28,1)
        )
    )

    model.add(MaxPooling2D(pool_size=(2,2)))

    model.add(
        Conv2D(
            64,
            (3,3),
            activation='relu'
        )
    )

    model.add(MaxPooling2D(pool_size=(2,2)))

    model.add(
        Conv2D(
            64,
            (3,3),
            activation='relu'
        )
    )

    model.add(Flatten())

    model.add(Dense(128, activation='relu'))

    model.add(Dropout(0.5))

    model.add(Dense(10, activation='softmax'))

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model

import cv2
import numpy as np


def preprocess_image(image_path):

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    img = cv2.resize(img, (28,28))

    img = cv2.bitwise_not(img)

    img = img.astype("float32") / 255.0

    img = np.expand_dims(img, axis=-1)

    img = np.expand_dims(img, axis=0)

    return img

import os
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

from model import build_model


# ------------------------------------
# Create model directory
# ------------------------------------
os.makedirs("models", exist_ok=True)


# ------------------------------------
# Load MNIST Dataset
# ------------------------------------
(x_train, y_train), (x_test, y_test) = mnist.load_data()


print("Training Images :", x_train.shape)
print("Testing Images  :", x_test.shape)


# ------------------------------------
# Normalize Images
# ------------------------------------
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0


# CNN expects (28,28,1)
x_train = np.expand_dims(x_train, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)


# ------------------------------------
# One-Hot Encode Labels
# ------------------------------------
y_train_cat = to_categorical(y_train, 10)
y_test_cat = to_categorical(y_test, 10)


# ------------------------------------
# Build CNN Model
# ------------------------------------
model = build_model()

model.summary()


# ------------------------------------
# Train Model
# ------------------------------------
history = model.fit(
    x_train,
    y_train_cat,
    validation_split=0.2,
    epochs=10,
    batch_size=64,
    verbose=1
)


# ------------------------------------
# Evaluate Model
# ------------------------------------
loss, accuracy = model.evaluate(
    x_test,
    y_test_cat,
    verbose=0
)

print("\nTest Loss:", loss)
print("Test Accuracy:", accuracy)


# ------------------------------------
# Save Model
# ------------------------------------
model.save("models/cnn_model.h5")

print("\nModel saved successfully.")


# ------------------------------------
# Predictions
# ------------------------------------
predictions = model.predict(x_test)

predicted_classes = np.argmax(predictions, axis=1)


# ------------------------------------
# Classification Report
# ------------------------------------
print("\nClassification Report\n")

print(
    classification_report(
        y_test,
        predicted_classes
    )
)


# ------------------------------------
# Confusion Matrix
# ------------------------------------
cm = confusion_matrix(
    y_test,
    predicted_classes
)

print("\nConfusion Matrix\n")

print(cm)


# ------------------------------------
# Plot Accuracy
# ------------------------------------
plt.figure(figsize=(8,5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Model Accuracy")
plt.legend()

plt.savefig("accuracy.png")

plt.show()


# ------------------------------------
# Plot Loss
# ------------------------------------
plt.figure(figsize=(8,5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Model Loss")
plt.legend()

plt.savefig("loss.png")

plt.show()

python train.py

models/
└── cnn_model.h5
accuracy.png
loss.png

import cv2
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from utils import preprocess_image


# -------------------------------
# Load Trained Model
# -------------------------------
model = load_model("models/cnn_model.h5")


# -------------------------------
# Image Path
# -------------------------------
image_path = "sample.png"


# -------------------------------
# Preprocess Image
# -------------------------------
processed_image = preprocess_image(image_path)


# -------------------------------
# Predict
# -------------------------------
prediction = model.predict(processed_image)

predicted_digit = np.argmax(prediction)

confidence = np.max(prediction) * 100


print("-" * 40)
print("Prediction :", predicted_digit)
print("Confidence :", round(confidence, 2), "%")
print("-" * 40)


# -------------------------------
# Display Image
# -------------------------------
original = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

plt.imshow(original, cmap="gray")

plt.title(
    f"Prediction: {predicted_digit}\nConfidence: {confidence:.2f}%"
)

plt.axis("off")

plt.show()

sample.png
Handwritten-Character-Recognition/
│
├── sample.png
├── train.py
├── predict.py
├── utils.py
├── model.py
└── models/
      cnn_model.h5

python predict.py
----------------------------------------
Prediction : 7
Confidence : 99.84 %
----------------------------------------
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix


def preprocess_image(image_path):
    """
    Load and preprocess an image for prediction.
    """

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = cv2.resize(img, (28, 28))

    img = cv2.bitwise_not(img)

    img = img.astype("float32") / 255.0

    img = np.expand_dims(img, axis=-1)

    img = np.expand_dims(img, axis=0)

    return img


def plot_sample_images(images, labels):

    plt.figure(figsize=(10, 5))

    for i in range(10):

        plt.subplot(2, 5, i + 1)

        plt.imshow(images[i], cmap="gray")

        plt.title(f"Label: {labels[i]}")

        plt.axis("off")

    plt.tight_layout()

    plt.show()


def plot_training_history(history):

    plt.figure(figsize=(8, 5))

    plt.plot(history.history["accuracy"], label="Training Accuracy")

    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

    plt.xlabel("Epoch")

    plt.ylabel("Accuracy")

    plt.title("Training Accuracy")

    plt.legend()

    plt.grid(True)

    plt.savefig("accuracy.png")

    plt.show()

    plt.figure(figsize=(8, 5))

    plt.plot(history.history["loss"], label="Training Loss")

    plt.plot(history.history["val_loss"], label="Validation Loss")

    plt.xlabel("Epoch")

    plt.ylabel("Loss")

    plt.title("Training Loss")

    plt.legend()

    plt.grid(True)

    plt.savefig("loss.png")

    plt.show()


def show_confusion_matrix(y_true, y_pred):

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues"
    )

    plt.xlabel("Predicted Label")

    plt.ylabel("True Label")

    plt.title("Confusion Matrix")

    plt.savefig("confusion_matrix.png")

    plt.show()


def predict_single(model, image_path):

    img = preprocess_image(image_path)

    prediction = model.predict(img)

    digit = np.argmax(prediction)

    confidence = float(np.max(prediction) * 100)

    return digit, confidence
from utils import (
    plot_sample_images,
    plot_training_history,
    show_confusion_matrix
)

plot_sample_images(x_train, y_train)
show_confusion_matrix(
    y_test,
    predicted_classes
)
plot_training_history(history)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout
from tensorflow.keras.layers import Flatten


def build_model():

    model = Sequential()

    model.add(
        Conv2D(
            32,
            (3,3),
            activation="relu",
            padding="same",
            input_shape=(28,28,1)
        )
    )

    model.add(BatchNormalization())

    model.add(
        Conv2D(
            32,
            (3,3),
            activation="relu",
            padding="same"
        )
    )

    model.add(MaxPooling2D())

    model.add(Dropout(0.25))

    model.add(
        Conv2D(
            64,
            (3,3),
            activation="relu",
            padding="same"
        )
    )

    model.add(BatchNormalization())

    model.add(
        Conv2D(
            64,
            (3,3),
            activation="relu",
            padding="same"
        )
    )

    model.add(MaxPooling2D())

    model.add(Dropout(0.25))

    model.add(Flatten())

    model.add(Dense(256, activation="relu"))

    model.add(Dropout(0.5))

    model.add(Dense(10, activation="softmax"))

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.callbacks import ReduceLROnPlateau

datagen = ImageDataGenerator(

    rotation_range=10,

    zoom_range=0.10,

    width_shift_range=0.10,

    height_shift_range=0.10

)

datagen.fit(x_train)
early_stop = EarlyStopping(

    monitor="val_loss",

    patience=5,

    restore_best_weights=True

)

checkpoint = ModelCheckpoint(

    "models/best_model.keras",

    save_best_only=True

)

reduce_lr = ReduceLROnPlateau(

    monitor="val_loss",

    factor=0.5,

    patience=2

)

history = model.fit(

    datagen.flow(
        x_train,
        y_train_cat,
        batch_size=64
    ),

    validation_data=(x_test, y_test_cat),

    epochs=20,

    callbacks=[
        early_stop,
        checkpoint,
        reduce_lr
    ],

    verbose=1
)

from extra_keras_datasets import emnist

(x_train, y_train), (x_test, y_test) = emnist.load_data(type="letters")
