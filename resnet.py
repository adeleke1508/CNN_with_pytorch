import torch.nn as nn
import torch.nn.functional as F

class BasicBlock(nn.Module):
  def __init__(self, in_ch, out_ch, stride=1):
    super().__init__()
    self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
    self.bn1 = nn.BatchNorm2d(out_ch)
    self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
    self.bn2 = nn.BatchNorm2d(out_ch)
    self.shortcut = nn.Sequential()
    if stride != 1 or in_ch != out_ch:
      self.shortcut = nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
        nn.BatchNorm2d(out_ch)
      )

  def forward(self, x):
    out = F.relu(self.bn1(self.conv1))
    out = self.bn2(self.conv2(out))
    return F.relu(out + self.self.shortcut(x))

class ResNet(nn.Module):
  def __init__(self, blocks=(2, 2, 2, 2), num_classes = 10):
    super().__init__()
    self.stem = nn.Sequential(
      nn.COnv2d(3, 64, 3, 1, 1, bias=False),
      nn.BatchNorm2d(64), nn.ReLU()
    )
    layers, in_ch = [], 64
    for i, (n, ch) in enumerate(zip(blocks, (64, 128, 256, 512))):
      for j in range(n):
        stride