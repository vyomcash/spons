# problem statement: Convolutional neural network (CNN) Use any dataset of plant disease and design a plant
#disease detection system using CNN.

#dataset: rice leaf diseases (https://www.kaggle.com/datasets/vbookshelf/rice-leaf-diseases)

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.preprocessing import image
from tensorflow.keras import layers, models

import matplotlib.pyplot as plt
import numpy as np
import os
import random

# Dataset path
dataset_path = "rice_leaf_diseases"

# Image Preprocessing
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

# Training data
train_data = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

# Validation data
val_data = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

# Build CNN Model
model = models.Sequential([

    layers.Conv2D(
        32,
        (3,3),
        activation='relu',
        input_shape=(224,224,3)
    ),

    layers.MaxPooling2D(2,2),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Flatten(),

    layers.Dense(128, activation='relu'),

    layers.Dense(3, activation='softmax')

])

# Compile Model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Train Model
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=5
)

# Plot Accuracy Graph
plt.plot(history.history['accuracy'], label='Training Accuracy')

plt.plot(history.history['val_accuracy'],
        label='Validation Accuracy')

plt.title("Training vs Validation Accuracy")

plt.xlabel("Epochs")
plt.ylabel("Accuracy")

plt.legend()
plt.show()

# -----------------------------------
# Test Model on Random Image
# -----------------------------------

# Get all class folders
classes = os.listdir(dataset_path)

# Select random class
random_class = random.choice(classes)

# Select random image
class_path = os.path.join(dataset_path, random_class)

images = os.listdir(class_path)

random_image = random.choice(images)

img_path = os.path.join(class_path, random_image)

print("\nActual Class:", random_class)

# Load image
img = image.load_img(img_path, target_size=(224,224))

# Convert image to array
img_array = image.img_to_array(img)

# Reshape image
img_array = np.expand_dims(img_array, axis=0)

# Normalize image
img_array = img_array / 255.0

# Predict image class
prediction = model.predict(img_array)

# Get class names
class_names = list(train_data.class_indices.keys())

# Print prediction
print("Predicted Class:",
    class_names[np.argmax(prediction)])