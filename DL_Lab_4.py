# Problem Statement: Write a program to implement the naïve Bayesian classifier for a sample training data set
#stored as a .CSV file. Compute the accuracy of the classifier, considering few test data sets.

# Dataset: wine quality (https://www.kaggle.com/datasets/yasserh/wine-quality-dataset)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix


data = pd.read_csv("WineQT.csv", sep=',')
print("First 5 rows of dataset:")
print(data.head())
print("\nDataset Shape:", data.shape)

data = data.drop(columns=['Id'])

# Convert quality into binary class
# Good wine = 1 (quality >= 7)
# Bad wine = 0 (quality < 7)
data['quality'] = data['quality'].apply(lambda x: 1 if x >= 7 else 0)
print("\nClass Distribution:")
print(data['quality'].value_counts())


# Separating features and target variable
X = data.drop('quality', axis=1)
y = data['quality']


# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)
print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# Creating Naive Bayes classifier model
model = GaussianNB()


# Training the model using training data
model.fit(X_train, y_train)


# Predicting the test dataset
y_pred = model.predict(X_test)


# Calculate accuracy of the classifier
accuracy = accuracy_score(y_test, y_pred)


# Display results
print("\nPredicted values:", y_pred[:20])
print("Actual values:", y_test.values[:20])


print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


print("\nAccuracy of Naive Bayes Classifier:", accuracy * 100, "%")