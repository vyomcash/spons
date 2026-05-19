# problem statement: Use MNIST Fashion Dataset and create a classifier to classify fashion clothing into
#categories. Using CNN

# dataset: fashion-mnist (called using api)

import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import numpy as np

# Load Fashion MNIST Dataset
fashion_mnist = tf.keras.datasets.fashion_mnist

(train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()

# Normalize images
train_images = train_images / 255.0
test_images = test_images / 255.0

# Reshape images for CNN
train_images = train_images.reshape(
    (train_images.shape[0], 28, 28, 1)
)

test_images = test_images.reshape(
    (test_images.shape[0], 28, 28, 1)
)

# Class Names
class_names = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

# Build CNN Model
model = models.Sequential([

    layers.Conv2D(
        32,
        (3,3),
        activation='relu',
        input_shape=(28,28,1)
    ),

    layers.MaxPooling2D((2,2)),

    layers.Conv2D(64, (3,3), activation='relu'),

    layers.MaxPooling2D((2,2)),

    layers.Flatten(),

    layers.Dense(64, activation='relu'),

    layers.Dense(10, activation='softmax')

])

# Compile Model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train Model
history = model.fit(
    train_images,
    train_labels,
    epochs=5,
    validation_data=(test_images, test_labels)
)

# Evaluate Model
test_loss, test_acc = model.evaluate(
    test_images,
    test_labels
)

print("\nTest Accuracy:", test_acc)

# Accuracy Graph
plt.plot(
    history.history['accuracy'],
    label='Training Accuracy'
)

plt.plot(
    history.history['val_accuracy'],
    label='Validation Accuracy'
)

plt.title("Training vs Validation Accuracy")

plt.xlabel("Epochs")
plt.ylabel("Accuracy")

plt.legend()

plt.show()

# Predict Random Test Image
prediction = model.predict(test_images)

index = 72

print("\nActual:",
    class_names[test_labels[index]])

print("Predicted:",
    class_names[np.argmax(prediction[index])])

# Show Image
plt.imshow(
    test_images[index].reshape(28,28),
    cmap='gray'
)

plt.title(
    "Actual: " + class_names[test_labels[index]]
)

plt.axis('off')

plt.show()