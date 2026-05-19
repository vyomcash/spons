# problem statement: Design an object detection model using deep neural networks for simple objects.
#a. Select appropriate dataset and perform data pre-processing
#b. Define architecture in terms of layers
#c. Evaluate Model performance Label the object with appropriate text.

#dataset: cifar-10 (called using api)

import tensorflow as tf
from tensorflow.keras import layers, models

import matplotlib.pyplot as plt
import numpy as np

# Load CIFAR-10 Dataset
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.cifar10.load_data()

# Normalize images
X_train = X_train / 255.0
X_test = X_test / 255.0

# Class labels
class_names = [
    'Airplane',
    'Automobile',
    'Bird',
    'Cat',
    'Deer',
    'Dog',
    'Frog',
    'Horse',
    'Ship',
    'Truck'
]

# Build CNN Model
model = models.Sequential()

model.add(
    layers.Conv2D(
        32,
        (3,3),
        activation='relu',
        input_shape=(32,32,3)
    )
)

model.add(layers.MaxPooling2D((2,2)))

model.add(
    layers.Conv2D(
        64,
        (3,3),
        activation='relu'
    )
)

model.add(layers.MaxPooling2D((2,2)))

model.add(layers.Flatten())

model.add(layers.Dense(64, activation='relu'))

model.add(layers.Dense(10, activation='softmax'))

# Compile Model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train Model
history = model.fit(
    X_train,
    y_train,
    epochs=5,
    validation_data=(X_test, y_test)
)

# Evaluate Model
test_loss, test_acc = model.evaluate(X_test, y_test)

print("\nTest Accuracy:", test_acc)

# Predict Objects
predictions = model.predict(X_test)

# Select image index
index = 15

# Actual and Predicted Labels
actual_label = class_names[y_test[index][0]]

predicted_label = class_names[
    np.argmax(predictions[index])
]

print("\nActual Object:", actual_label)

print("Predicted Object:", predicted_label)

# Display Image
plt.imshow(X_test[index])

plt.title(
    "Predicted: " + predicted_label
)

plt.axis('off')

plt.show()