import numpy as np
import pandas as pd
from pathlib import Path


# ==========================================
# TEST DATASET CONFIGURATION
# ==========================================

ALPHA = 0.01
BASE_TEMPERATURE = 100.0
AMPLITUDE = 400.0
DOMAIN_LENGTH = 10.0

NUM_SAMPLES = 5000

# Different from the original training seed (42)
TEST_RANDOM_SEED = 2026


# ==========================================
# ANALYTICAL HEAT EQUATION
# ==========================================

def calculate_temperature(x, y, z, t):

    k = np.pi / DOMAIN_LENGTH

    spatial_profile = (
        np.sin(k * (x + 5))
        * np.sin(k * (y + 5))
        * np.sin(k * (z + 5))
    )

    decay = np.exp(
        -3 * ALPHA * (k ** 2) * t
    )

    return (
        BASE_TEMPERATURE
        + AMPLITUDE * spatial_profile * decay
    )


# ==========================================
# GENERATE INDEPENDENT TEST DATA
# ==========================================

def generate_test_dataset():

    print("\nGenerating independent AeroTwin test dataset...")

    np.random.seed(TEST_RANDOM_SEED)

    x = np.random.uniform(-5, 5, NUM_SAMPLES)
    y = np.random.uniform(-5, 5, NUM_SAMPLES)
    z = np.random.uniform(-5, 5, NUM_SAMPLES)
    t = np.random.uniform(0, 1, NUM_SAMPLES)

    temperature = calculate_temperature(
        x, y, z, t
    )

    dataset = pd.DataFrame({
        "X": x,
        "Y": y,
        "Z": z,
        "Time": t,
        "Temperature": temperature,
    })

    project_root = Path(__file__).resolve().parents[2]

    output_path = (
        project_root
        / "data"
        / "aerotwin_3d_independent_test.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset.to_csv(
        output_path,
        index=False,
    )

    print("\nIndependent test dataset generated!")

    print("Samples:", len(dataset))

    print("Random seed:", TEST_RANDOM_SEED)

    print(
        "Temperature range:",
        dataset["Temperature"].min(),
        "to",
        dataset["Temperature"].max(),
    )

    print("Missing values:", dataset.isnull().sum().sum())

    print("Saved to:", output_path)

    return dataset


if __name__ == "__main__":

    generate_test_dataset()