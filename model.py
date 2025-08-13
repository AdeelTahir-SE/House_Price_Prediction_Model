from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import pandas as pd

# Column names for the Boston Housing dataset
columns = [
    'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE',
    'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT', 'MEDV'
]

# Load the dataset
df = pd.read_csv("./housing.csv", delim_whitespace=True, names=columns)

# Split features and target
features = df.iloc[:, :-1]  # All columns except last
target = df['MEDV']         # Last column

# Normalization (Min-Max scaling)
features = (features - features.min()) / (features.max() - features.min())

# Build the model and save
model = Sequential([
    Dense(units=20, activation="relu",input_shape=(features.shape[1],)),
    Dense(1)  # Output layer
])

# Compile the model
model.compile(optimizer='adam', loss='mean_squared_error')

# Train the model
model.fit(features, target, epochs=200, verbose=1)

# Save the model to file
model.save("house_price_prediction_model.h5")


