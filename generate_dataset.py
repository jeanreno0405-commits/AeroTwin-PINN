import numpy as np
import pandas as pd
from pathlib import Path


# Physical parameters
ALPHA = 0.01
BASE_TEMPERATURE = 100.0
AMPLITUDE = 400.0
DOMAIN_LENGTH = 10.0

NUM_SAMPLES = 20000

def calculate_temperature(x, y, z, t):
    """
    Analytical solution of the 3D transient heat equation.

    Fixed temperature boundaries:
    T = 100 at all six spatial boundaries.
    """

    k = np.pi / DOMAIN_LENGTH

    spatial_profile = (
        np.sin(k * (x + 5))
        * np.sin(k * (y + 5))
        * np.sin(k * (z + 5))
    )

    decay = np.exp(
        -3 * ALPHA * (k ** 2) * t
    )

    temperature = (
        BASE_TEMPERATURE
        + AMPLITUDE * spatial_profile * decay
    )

    return temperature


def generate_dataset():

    print("Generating synthetic 3D thermal dataset...")

    np.random.seed(42)

    # Generate random spatial and temporal coordinates
    x = np.random.uniform(-5, 5, NUM_SAMPLES)
    y = np.random.uniform(-5, 5, NUM_SAMPLES)
    z = np.random.uniform(-5, 5, NUM_SAMPLES)
    t = np.random.uniform(0, 1, NUM_SAMPLES)

    # Calculate analytical temperature
    temperature = calculate_temperature(x, y, z, t)

    # Create dataframe
    dataset = pd.DataFrame({
        "X": x,
        "Y": y,
        "Z": z,
        "Time": t,
        "Temperature": temperature
    })

    # Save dataset
    project_root = Path(__file__).resolve().parents[2]

    output_directory = project_root / "data"
    output_directory.mkdir(exist_ok=True)

    output_path = output_directory / "aerotwin_3d_synthetic.csv"

    dataset.to_csv(output_path, index=False)

    print("\nDataset generated successfully!")
    print("Number of samples:", len(dataset))
    print("Columns:", list(dataset.columns))
    print("Temperature range:")
    print(dataset["Temperature"].min(), "to", dataset["Temperature"].max())
    print("Saved to:", output_path)

    return dataset


if __name__ == "__main__":
    generate_dataset()