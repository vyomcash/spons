# problem statement: Write a program to implement k-Nearest Neighbour algorithm to classify the iris data set.
#Print both correct and wrong predictions. Python ML library classes can be used for this Problem.

# dataset: penguins (https://www.kaggle.com/datasets/jaeyunju/penguins)

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score


data = pd.read_csv("penguins.csv")
print("Dataset Shape:", data.shape)
print(data.head())


data = data.dropna()     #removing missing values


X = data[['bill_length_mm', 'bill_depth_mm','flipper_length_mm', 'body_mass_g']]    #input variables

y = data['sex']        #target variable. male or female


label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)       #converting target labels to numeric (0 and 1)


X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.3, random_state=42
)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


knn = KNeighborsClassifier(n_neighbors=3)    #KNN Classifier with K=3
knn.fit(X_train_scaled, y_train)


y_pred = knn.predict(X_test_scaled) 


print("\nCorrect Predictions:")
for i in range(len(y_test)):
    if y_test[i] == y_pred[i]:
        print(f"Actual: {label_encoder.inverse_transform([y_test[i]])[0]}, "
            f"Predicted: {label_encoder.inverse_transform([y_pred[i]])[0]}")

print("\nWrong Predictions:")
for i in range(len(y_test)):
    if y_test[i] != y_pred[i]:
        print(f"Actual: {label_encoder.inverse_transform([y_test[i]])[0]}, "
            f"Predicted: {label_encoder.inverse_transform([y_pred[i]])[0]}")


accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy * 100, "%")
