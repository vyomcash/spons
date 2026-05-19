# problem statement: Implement a basic RNN for handling sequential data.
#a. Build an RNN for a time-series prediction task.
#b. Train on sequential data (e.g., stock prices).
#c. Evaluate the model using MSE or RMSE for regression tasks.
#d. Visualize predictions vs actual values over time.


# dataset: adani ports (https://www.kaggle.com/datasets/rohanrao/nifty50-stock-market-data)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, SimpleRNN

# Load dataset
df = pd.read_csv("ADANIPORTS.csv")

# Convert Date column
df['Date'] = pd.to_datetime(df['Date'])

# Sort by date
df = df.sort_values('Date')

# Use Close price
data = df[['Close']]

# Normalize data
scaler = MinMaxScaler(feature_range=(0,1))
scaled_data = scaler.fit_transform(data)

# Create sequences using previous 60 days
X = []
y = []

for i in range(60, len(scaled_data)):
    X.append(scaled_data[i-60:i, 0])
    y.append(scaled_data[i, 0])

X = np.array(X)
y = np.array(y)

# Reshape data for RNN
X = X.reshape(X.shape[0], X.shape[1], 1)

# Train-Test Split
split = int(0.8 * len(X))

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

# Build Simple RNN Model
model = Sequential()

model.add(
    SimpleRNN(
        50,
        activation='tanh',
        input_shape=(X.shape[1], 1)
    )
)

model.add(Dense(1))

# Compile model
model.compile(
    optimizer='adam',
    loss='mean_squared_error'
)

# Train model
model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32
)

# Predictions
predictions = model.predict(X_test)

# Convert back to original values
predictions = scaler.inverse_transform(predictions)

y_test_actual = scaler.inverse_transform(
    y_test.reshape(-1,1)
)

# Calculate MSE and RMSE
mse = mean_squared_error(y_test_actual, predictions)

rmse = np.sqrt(mse)

print("\nModel Evaluation")
print("MSE :", mse)
print("RMSE :", rmse)

# Print sample predictions
print("\nSample Predictions:\n")

for i in range(5):
    print("Actual Price:", y_test_actual[i][0])
    print("Predicted Price:", predictions[i][0])
    print("----------------------")

# Plot results
plt.figure(figsize=(10,5))

plt.plot(y_test_actual, label='Actual Price')

plt.plot(predictions, label='Predicted Price')

plt.title("RNN Stock Price Prediction")

plt.xlabel("Time")
plt.ylabel("Stock Price")

plt.legend()

plt.show()
