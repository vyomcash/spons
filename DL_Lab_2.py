# problem statement: Implement Simple and Multiple Linear Regression to predict continuous variables.
#a. Perform data preprocessing (handle missing values, feature scaling).
#b. Fit a Simple Linear Regression model on a dataset (e.g., predicting house prices).
#c. Extend to Multiple Linear Regression with multiple features.
#d. Evaluate models using MSE, RMSE, and R² Score.
#e. Visualize the regression line and predictions.

# dataset: car price prediction (https://www.kaggle.com/datasets/sidharth178/car-prices-dataset)


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("cars_train.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# Drop unnecessary column
df = df.drop(columns=['ID'])

# Handle missing values in Levy
df['Levy'] = df['Levy'].replace('-', np.nan)
df['Levy'] = pd.to_numeric(df['Levy'])

# Clean Engine volume column
df['Engine volume'] = df['Engine volume'].str.replace('Turbo', '', regex=False)
df['Engine volume'] = pd.to_numeric(df['Engine volume'])

# Clean Mileage column
df['Mileage'] = df['Mileage'].str.replace(' km', '', regex=False)
df['Mileage'] = pd.to_numeric(df['Mileage'])

# Convert categorical values to numeric
df['Leather interior'] = df['Leather interior'].map({'Yes':1, 'No':0})

# Fill missing values
df = df.fillna(df.median(numeric_only=True))

# Remove outliers
df = df[df['Price'] < 200000]

# Features and Target
y = df['Price']
X = df.drop(columns=['Price'])

# Remove Model column
if 'Model' in X.columns:
    X = X.drop(columns=['Model'])

# Numerical columns
num_cols = [
    'Levy',
    'Prod. year',
    'Engine volume',
    'Mileage',
    'Cylinders',
    'Airbags',
    'Leather interior'
]

# Categorical columns
cat_cols = [col for col in X.columns if col not in num_cols]

# -----------------------------------
# Multiple Linear Regression
# -----------------------------------

# Train-test split
X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale only numerical columns
scaler_m = StandardScaler()

X_train_m[num_cols] = scaler_m.fit_transform(X_train_m[num_cols])
X_test_m[num_cols] = scaler_m.transform(X_test_m[num_cols])

# Convert categorical columns into numeric
X_train_m = pd.get_dummies(X_train_m, columns=cat_cols, drop_first=True)
X_test_m = pd.get_dummies(X_test_m, columns=cat_cols, drop_first=True)

# Align train and test columns
X_train_m, X_test_m = X_train_m.align(
    X_test_m,
    join='left',
    axis=1,
    fill_value=0
)

# Train model
multiple_model = LinearRegression()
multiple_model.fit(X_train_m, y_train_m)

# Prediction
y_pred_m = multiple_model.predict(X_test_m)

# Evaluation
mse_m = mean_squared_error(y_test_m, y_pred_m)
rmse_m = np.sqrt(mse_m)
r2_m = r2_score(y_test_m, y_pred_m)

print("\n--- Multiple Linear Regression ---")
print("MSE:", mse_m)
print("RMSE:", rmse_m)
print("R2 Score:", r2_m)

# -----------------------------------
# Simple Linear Regression
# -----------------------------------

X_simple = df[['Engine volume']]

X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
    X_simple, y, test_size=0.2, random_state=42
)

# Feature scaling
scaler_s = StandardScaler()

X_train_s = scaler_s.fit_transform(X_train_s)
X_test_s = scaler_s.transform(X_test_s)

# Train model
simple_model = LinearRegression()
simple_model.fit(X_train_s, y_train_s)

# Prediction
y_pred_s = simple_model.predict(X_test_s)

# Evaluation
mse_s = mean_squared_error(y_test_s, y_pred_s)
rmse_s = np.sqrt(mse_s)
r2_s = r2_score(y_test_s, y_pred_s)

print("\n--- Simple Linear Regression ---")
print("MSE:", mse_s)
print("RMSE:", rmse_s)
print("R2 Score:", r2_s)

# -----------------------------------
# Visualization
# -----------------------------------

# Simple Linear Regression Plot
plt.figure(figsize=(8,6))

plt.scatter(X_test_s, y_test_s, color='blue', label='Actual')
plt.scatter(X_test_s, y_pred_s, color='red', label='Predicted')

plt.title("Simple Linear Regression")
plt.xlabel("Engine Volume")
plt.ylabel("Price")

plt.legend()
plt.show()

# Multiple Linear Regression Plot
plt.figure(figsize=(8,6))

plt.scatter(y_test_m, y_pred_m)

plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")

plt.title("Multiple Linear Regression")

plt.plot(
    [y_test_m.min(), y_test_m.max()],
    [y_test_m.min(), y_test_m.max()],
    'r'
)

plt.show()