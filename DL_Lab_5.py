
# Problem statement: Learn Decision trees for regression and classification problem
#a. Split the data set into training and test sets.
#b. Build the decision tree
#c. Check model performances on training and test data sets.
#d. Apply cost complexity pruning to overcome overfitting problem
#e. Apply Random Forest algorithm to overcome overfitting problem.
#f. Apply Ada-boost ensemble method on Decision stumps.

# Dataset: wine quality (https://www.kaggle.com/datasets/yasserh/wine-quality-dataset)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier

# Load dataset
data = pd.read_csv("WineQT.csv")

# Remove Id column if present
if 'Id' in data.columns:
    data = data.drop('Id', axis=1)

print("Dataset Shape:", data.shape)

# Convert quality into binary classification
# Good Wine = 1
# Bad Wine = 0
data['quality'] = data['quality'].apply(
    lambda x: 1 if x >= 7 else 0
)

print("\nClass Distribution:")
print(data['quality'].value_counts())

# Features and Target
X = data.drop('quality', axis=1)
y = data['quality']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# -----------------------------------
# Decision Tree Classifier
# -----------------------------------

dt_model = DecisionTreeClassifier(random_state=42)

dt_model.fit(X_train, y_train)

train_pred = dt_model.predict(X_train)
test_pred = dt_model.predict(X_test)

print("\nDecision Tree Accuracy")
print("Training Accuracy:", accuracy_score(y_train, train_pred))
print("Testing Accuracy:", accuracy_score(y_test, test_pred))

# -----------------------------------
# Cost Complexity Pruning
# -----------------------------------

path = dt_model.cost_complexity_pruning_path(X_train, y_train)

ccp_alphas = path.ccp_alphas

pruned_model = DecisionTreeClassifier(
    ccp_alpha=ccp_alphas[5],
    random_state=42
)

pruned_model.fit(X_train, y_train)

pruned_pred = pruned_model.predict(X_test)

print("\nPruned Tree Accuracy:",
    accuracy_score(y_test, pruned_pred))

# -----------------------------------
# Random Forest Classifier
# -----------------------------------

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

print("\nRandom Forest Accuracy:",
    accuracy_score(y_test, rf_pred))

# -----------------------------------
# AdaBoost with Decision Stumps
# -----------------------------------

stump = DecisionTreeClassifier(max_depth=1)

ada_model = AdaBoostClassifier(
    estimator=stump,
    n_estimators=50,
    algorithm="SAMME",
    random_state=42
)

ada_model.fit(X_train, y_train)

ada_pred = ada_model.predict(X_test)

print("\nAdaBoost Accuracy:",
    accuracy_score(y_test, ada_pred))

# -----------------------------------
# Decision Tree Visualization
# -----------------------------------

plt.figure(figsize=(16,8))

plot_tree(
    dt_model,
    feature_names=X.columns,
    class_names=["Bad Wine", "Good Wine"],
    filled=True
)

plt.title("Decision Tree Visualization")

plt.tight_layout()
plt.show()
