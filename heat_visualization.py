import numpy as np
import matplotlib.pyplot as plt

# Create spatial coordinates
x = np.linspace(-5, 5, 100)
y = np.linspace(-5, 5, 100)

X, Y = np.meshgrid(x, y)

# Create an illustrative temperature distribution
T = 100 + 400 * np.exp(-(X**2 + Y**2) / 5)

# Display temperature distribution
plt.figure(figsize=(8, 6))

plt.contourf(X, Y, T, levels=50, cmap="hot")

plt.colorbar(label="Temperature (°C)")

plt.xlabel("X Position")
plt.ylabel("Y Position")

plt.title("AeroTwin - Temperature Distribution")

plt.show()