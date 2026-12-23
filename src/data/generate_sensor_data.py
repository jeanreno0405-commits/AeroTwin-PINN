
import numpy as np
import pandas as pd
from pathlib import Path

# Set random seed for reproducibility
np.random.seed(42)

# Thermal diffusivity
alpha = 0.01

# Initial temperature parameters
initial_temperature = 100
amplitude = 400
sigma_squared = 5

# Generate sensor locations
number_of_sensors = 200

x = np.random.uniform(-5, 5, number_of_sensors)
y = np.random.uniform(-5, 5, number_of_sensors)

# Generate measurement times
time = np.random.uniform(0, 10, number_of_sensors)

# Calculate temperature using 2D heat equation
denominator = sigma_squared + 4 * alpha * time

temperature = (
    initial_temperature
    + amplitude
    * (sigma_squared / denominator)
    * np.exp(-(x**2 + y**2) / denominator)
)

# Add measurement noise
temperature += np.random.normal(0, 2, number_of_sensors)

# Create dataset
data = pd.DataFrame({
    "X": x,
    "Y": y,
    "Time": time,
    "Temperature": temperature
})

# Data validation
assert not data.isnull().values.any(), "Missing values detected!"
assert len(data) == number_of_sensors, "Incorrect sensor count!"
assert (data["Temperature"] > 0).all(), "Invalid temperature detected!"

# Create output directory automatically
output_dir = Path("data")
output_dir.mkdir(parents=True, exist_ok=True)

# Save dataset
output_file = output_dir / "sensor_data.csv"
data.to_csv(output_file, index=False)

# Display results
print("AeroTwin Sensor Dataset Created!")
print("--------------------------------")
print(data.head())

print("\nDataset Statistics:")
print(data.describe())

print("\nData Validation:")
print("Missing values:", data.isnull().sum().sum())
print("Total sensor readings:", len(data))
print("Minimum temperature:", round(data["Temperature"].min(), 2))
print("Maximum temperature:", round(data["Temperature"].max(), 2))

print("\nDataset saved to:", output_file)
