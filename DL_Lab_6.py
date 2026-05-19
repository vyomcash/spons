#Build a Multiclass classifier using the CNN model. Use MNIST or any other suitable dataset.
#a. Perform Data Pre-processing
#b. Define Model and perform training
#c. Evaluate Results using confusion matrix

# dataset: fashion-mnist (https://www.kaggle.com/datasets/zalando-research/fashionmnist)

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns



train = pd.read_csv("fashion-mnist_train.csv")
test = pd.read_csv("fashion-mnist_test.csv")


# Separate features(which are pixel values) and labels(representing clothing categories)
X_train = train.iloc[:,1:].values
y_train = train.iloc[:,0].values

X_test = test.iloc[:,1:].values
y_test = test.iloc[:,0].values


# Normalize pixel values to a range of 0 to 1
X_train = X_train / 255.0
X_test = X_test / 255.0


# Reshape for CNN (28x28x1)
X_train = X_train.reshape(-1,28,28,1)
X_test = X_test.reshape(-1,28,28,1)

print("Training shape:", X_train.shape)


# Define CNN Model consisting of convolutional layers(learn), pooling layers(reduce size), and dense layers for classification
model = models.Sequential()

model.add(layers.Conv2D(32,(3,3),activation='relu',input_shape=(28,28,1)))
model.add(layers.MaxPooling2D((2,2)))

model.add(layers.Conv2D(64,(3,3),activation='relu'))
model.add(layers.MaxPooling2D((2,2)))

model.add(layers.Flatten())

model.add(layers.Dense(64,activation='relu'))

model.add(layers.Dense(10,activation='softmax'))


# Compile Model (updates weights )
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)


# Train Model for 5 epochs with a batch size of 64 and validate on test data
model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=64,
    validation_data=(X_test,y_test)
)


# Evaluate Model on test data and print accuracy
loss, accuracy = model.evaluate(X_test,y_test)
print("Test Accuracy:", accuracy)


# Confusion Matrix
predictions = model.predict(X_test)
predicted_labels = np.argmax(predictions,axis=1)

cm = confusion_matrix(y_test,predicted_labels)

plt.figure(figsize=(8,6))
sns.heatmap(cm,annot=True,fmt="d",cmap="Blues")

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()