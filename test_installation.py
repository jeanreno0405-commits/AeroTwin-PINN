import numpy as np
import pandas as pd
import matplotlib
import scipy
import torch
import deepxde as dde

print("AEROTWIN INSTALLATION CHECK")
print("---------------------------")

print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Matplotlib:", matplotlib.__version__)
print("SciPy:", scipy.__version__)
print("PyTorch:", torch.__version__)
print("DeepXDE:", dde.__version__)

print("\nPyTorch working:", torch.rand(3, 3))
print("\nGPU available:", torch.cuda.is_available())

print("\nAll installation checks completed!")