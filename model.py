import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np

def block(i, o):
  return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]

class CNN(nn.Module):
  def __init__(self, p=0.3):
    super().__init__()
    self.features = nn.Sequential(
      *block(3, 32), *block(32, 32), nn.MaxPool2d(2),
      *block(32, 64), *block(64, 64), nn.MaxPool2d(2),
      *block(64, 128), *block(128, 128), nn.MaxPool2d(2),
    )
    self.head = nn.Sequential(nn.Flatten(), nn.Dropout(p),
                              nn.Linear(2048, 128), nn.ReLU(inplace=True),
                              nn.Dropout(p), nn.Linear(128, 10))
  
  def forward(self, x):
    return self.head(self.features(x))
