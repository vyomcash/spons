# problem statement: Using LSTM for prediction of future weather of cities in Python

# dataset: daily delhi climate (https://www.kaggle.com/datasets/sumanthvrao/daily-climate-time-series-data)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM


# LOAD DATA
train_df = pd.read_csv("DailyDelhiClimateTrain.csv")
test_df = pd.read_csv("DailyDelhiClimateTest.csv")

# Convert date column
train_df['date'] = pd.to_datetime(train_df['date'])
test_df['date'] = pd.to_datetime(test_df['date'])

# Sort data
train_df = train_df.sort_values('date')
test_df = test_df.sort_values('date')

# Use only mean temperature column for prediction
train_data = train_df[['meantemp']]
test_data = test_df[['meantemp']]


#  NORMALIZE data between 0 to 1 for better performance of LSTM
scaler = MinMaxScaler(feature_range=(0,1))

train_scaled = scaler.fit_transform(train_data)
test_scaled = scaler.transform(test_data)


#  CREATE SEQUENCES (of past 30 days)
X_train = []
y_train = []

for i in range(30, len(train_scaled)):
    X_train.append(train_scaled[i-30:i, 0])
    y_train.append(train_scaled[i, 0])

X_train, y_train = np.array(X_train), np.array(y_train)
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)


#  PREPARE TEST DATA
# Combine last 30 days of train with test
total_data = pd.concat((train_data.tail(30), test_data), ignore_index=True)
total_scaled = scaler.transform(total_data)

X_test = []
y_test = test_scaled

for i in range(30, len(total_scaled)):
    X_test.append(total_scaled[i-30:i, 0])

X_test = np.array(X_test)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)


#  BUILD MODEL
model = Sequential()

model.add(LSTM(50, return_sequences=True, input_shape=(30,1)))
model.add(LSTM(50))
model.add(Dense(1))


#  COMPILE
model.compile(optimizer='adam', loss='mean_squared_error')


#  TRAIN
model.fit(X_train, y_train, epochs=10, batch_size=32)


#  PREDICT temp on test dataset
predictions = model.predict(X_test)
predictions = scaler.inverse_transform(predictions)

y_test_actual = scaler.inverse_transform(y_test)


#  SHOW SAMPLE OUTPUT
print("\nSample Predictions:\n")

for i in range(5):
    print(f"Day {i+1}")
    print("Actual Temp:    ", y_test_actual[i][0])
    print("Predicted Temp: ", predictions[i][0])
    print("-----------------------")


# PLOT GRAPH
plt.figure()
plt.plot(y_test_actual, label='Actual Temperature')
plt.plot(predictions, label='Predicted Temperature')
plt.legend()
plt.title("Weather Prediction using LSTM")
plt.xlabel("Time")
plt.ylabel("Temperature")
plt.show()