import numpy as np
import pandas as pd

# Set random seed for reproducibility
np.random.seed(42)

# Thermal diffusivity (reference value)
alpha = 0.01

# Initial temperature distribution parameters
initial_temperature = 100
amplitude = 400
sigma_squared = 5

# Generate sensor locations
number_of_sensors = 200

x = np.random.uniform(-5, 5, number_of_sensors)
y = np.random.uniform(-5, 5, number_of_sensors)

# Generate sensor measurement times
time = np.random.uniform(0, 10, number_of_sensors)

# Calculate temperature using the 2D heat equation solution
denominator = sigma_squared + 4 * alpha * time

temperature = (
    initial_temperature
    + amplitude
    * (sigma_squared / denominator)
    * np.exp(-(x**2 + y**2) / denominator)
)

# Add small measurement noise
temperature += np.random.normal(0, 2, number_of_sensors)

# Create dataset
data = pd.DataFrame({
    "X": x,
    "Y": y,
    "Time": time,
    "Temperature": temperature
})

# Save dataset
data.to_csv(
    "data/sensor_data.csv",
    index=False
)

print("AeroTwin Sensor Dataset Created!")
print("--------------------------------")
print(data.head())
print("--------------------------------")
print("Total sensor readings:", len(data))
print("Dataset saved to data/sensor_data.csv")

