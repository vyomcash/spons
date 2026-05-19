# problem statement: Train a CNN model using data augmentation to improve generalization.
#a. Apply data augmentation techniques like rotation, zooming, and flipping.
#b. Train the CNN on augmented data and compare performance with the original model.
#c. Plot training and validation accuracy for both models.

# dataset: cifar-10 (called using api)

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

import matplotlib.pyplot as plt

# Load CIFAR-10 Dataset
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.cifar10.load_data()

# Normalize images
X_train = X_train / 255.0
X_test = X_test / 255.0

# -----------------------------------
# Original CNN Model
# -----------------------------------

model1 = models.Sequential([

    layers.Conv2D(
        32,
        (3,3),
        activation='relu',
        input_shape=(32,32,3)
    ),

    layers.MaxPooling2D((2,2)),

    layers.Conv2D(64, (3,3), activation='relu'),

    layers.MaxPooling2D((2,2)),

    layers.Flatten(),

    layers.Dense(64, activation='relu'),

    layers.Dense(10, activation='softmax')

])

# Compile Model
model1.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train Original Model
history1 = model1.fit(
    X_train,
    y_train,
    epochs=5,
    validation_data=(X_test, y_test)
)

# Evaluate Original Model
loss1, acc1 = model1.evaluate(X_test, y_test)

print("\nOriginal Model Accuracy:", acc1)

# -----------------------------------
# Data Augmentation
# -----------------------------------

datagen = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

datagen.fit(X_train)

# -----------------------------------
# CNN with Augmentation
# -----------------------------------

model2 = models.Sequential([

    layers.Conv2D(
        32,
        (3,3),
        activation='relu',
        input_shape=(32,32,3)
    ),

    layers.MaxPooling2D((2,2)),

    layers.Conv2D(64, (3,3), activation='relu'),

    layers.MaxPooling2D((2,2)),

    layers.Flatten(),

    layers.Dense(64, activation='relu'),

    layers.Dense(10, activation='softmax')

])

# Compile Model
model2.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train Augmented Model
history2 = model2.fit(
    datagen.flow(X_train, y_train, batch_size=32),
    epochs=10,
    validation_data=(X_test, y_test)
)

# Evaluate Augmented Model
loss2, acc2 = model2.evaluate(X_test, y_test)

print("\nAugmented Model Accuracy:", acc2)

# -----------------------------------
# Plot Training Accuracy
# -----------------------------------

plt.figure(figsize=(8,5))

plt.plot(
    history1.history['accuracy'],
    label='Original Training Accuracy'
)

plt.plot(
    history2.history['accuracy'],
    label='Augmented Training Accuracy'
)

plt.title("Training Accuracy Comparison")

plt.xlabel("Epochs")
plt.ylabel("Accuracy")

plt.legend()

plt.show()

# -----------------------------------
# Plot Validation Accuracy
# -----------------------------------

plt.figure(figsize=(8,5))

plt.plot(
    history1.history['val_accuracy'],
    label='Original Validation Accuracy'
)

plt.plot(
    history2.history['val_accuracy'],
    label='Augmented Validation Accuracy'
)

plt.title("Validation Accuracy Comparison")

plt.xlabel("Epochs")
plt.ylabel("Accuracy")

plt.legend()

plt.show()