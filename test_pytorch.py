import torch

print("PyTorch Installation Successful!")

print("PyTorch Version:", torch.__version__)

print("Random Tensor:")

x = torch.rand(3, 3)

print(x)

print("GPU Available:", torch.cuda.is_available())