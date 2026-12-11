import torch
import thapi

with thapi.region():
    x = torch.randn(2048, 2048, device="cpu")
y = torch.matmul(x, x)
