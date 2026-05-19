# problem statement: Perform PCA in dimension reduction of numerical data
#a. Pre-process the data through standardization.
#b. Perform PCA to reduce dimension.
#c. Construct the scree plot.
#d. Data visualization in lower dimensional representation.

# dataset: Iris (https://www.kaggle.com/datasets/saurabh00007/iriscsv)


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Load dataset
data = pd.read_csv("iris.csv")
print("Dataset Shape:", data.shape)
print(data.head())

# Remove unnecessary column
data = data.drop(columns=['Id'])

# Features and target
X = data.iloc[:, 0:4]
y = data['Species']

# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA for scree plot
pca = PCA()
pca.fit(X_scaled)

# Scree Plot
plt.plot(range(1, 5), pca.explained_variance_ratio_, marker='o')
plt.xlabel("Principal Components")
plt.ylabel("Explained Variance Ratio")
plt.title("Scree Plot")
plt.grid()
plt.show()

# Reduce dimensions to 2
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("Reduced Shape:", X_pca.shape)

# Visualization
plt.figure(figsize=(8,5))

for species in y.unique():
    plt.scatter(
        X_pca[y == species, 0],
        X_pca[y == species, 1],
        label=species
    )

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA Visualization")
plt.legend()
plt.grid()
plt.show()