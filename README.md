# AeroTwin – Physics-Informed Neural Networks

## Project Overview
AeroTwin is an AI/ML project that demonstrates Physics-Informed Neural Networks (PINNs) for modelling heat transfer and estimating thermal properties in a simplified turbine-blade scenario.

The project combines deep learning, mathematical physics, and sensor data to explore temperature prediction.

## Objectives
- Develop a neural network using PyTorch.
- Implement the two-dimensional heat equation.
- Calculate physics-based loss using automatic differentiation.
- Train a PINN model.
- Generate simulated temperature sensor data.
- Estimate thermal diffusivity using an inverse problem.
- Visualize temperature predictions.

## Technologies Used
- Python
- PyTorch
- DeepXDE
- NumPy
- Pandas
- Matplotlib
- SciPy
- Scikit-learn

## Project Structure
```text
AeroTwin/
├── data/
│   └── sensor_data.csv
├── models/
│   └── aerotwin_pinn.pth
├── src/
│   ├── data/
│   │   └── generate_sensor_data.py
│   ├── pinn/
│   │   ├── model.py
│   │   ├── physics_loss.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   ├── inverse_problem.py
│   │   └── predict_visualization.py
│   └── visualization/
│       └── temperature_comparison.py
├── results/
├── notebooks/
├── docs/
├── requirements.txt
└── README.md
```

## Methodology
1. Create a PyTorch neural network.
2. Implement the heat equation.
3. Calculate physics-based loss.
4. Train the model using collocation points and initial and boundary conditions.
5. Generate synthetic temperature sensor measurements.
6. Estimate thermal diffusivity through an inverse problem.
7. Evaluate and visualize the results.

## Evaluation Metrics
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- R² Score

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the training:

```bash
python src/pinn/train.py
```

## Project Limitations
This is an educational prototype using synthetic sensor measurements and simplified heat-transfer assumptions. It has not been validated against experimental turbine data.

## Author
Jean Reno R

B.Tech Information Technology