import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

d = torch.tensor([[1,2,3,4,5],[6,7,8,9,10]])
X = torch.tensor([[[5]]])

print (X+d)