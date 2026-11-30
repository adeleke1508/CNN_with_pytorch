import torch.nn as nn
import torch.nn.functional as F

class BasicBlock(nn.Module):
  expansion = 1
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
    out = F.relu(self.bn1(self.conv1(x)))
    out = self.bn2(self.conv2(out))
    return F.relu(out + self.shortcut(x))

class ResNet(nn.Module):
  def __init__(self, block, blocks, num_classes = 10):
    super().__init__()
    self.stem = nn.Sequential(
      nn.Conv2d(3, 64, 3, 1, 1, bias=False),
      nn.BatchNorm2d(64), nn.ReLU()
    )
    layers, in_ch = [], 64
    for i, (n, width) in enumerate(zip(blocks, (64, 128, 256, 512))):
      for j in range(n):
        stride = 2 if (j == 0 and i > 0) else 1
        layers.append(block(in_ch, width, stride))
        in_ch = width * block.expansion
    self.layers = nn.Sequential(*layers)
    self.fc = nn.Linear(in_ch, num_classes)

  def forward(self, x):
    x = self.layers(self.stem(x))
    x = F.adaptive_avg_pool2d(x, 1).flatten(1)
    return self.fc(x)

class Bottleneck(nn.Module):
  expansion = 4

  def __init__(self, in_ch, width, stride=1):
    super().__init__()
    out_ch = width * self.expansion
    self.conv1 = nn.Conv2d(in_ch, width, 1, bias=False)
    self.bn1 = nn.BatchNorm2d(width)
    self.conv2 = nn.Conv2d(width, width, 3, stride, 1, bias=False)
    self.bn2 = self.BatchNorm2d(width)
    self.conv3 = nn.Conv2d(width, out_ch, 1, bias=False)
    self.bn3 = nn.BatchNorm2d(out_ch)
    self.shortcut = nn.Sequential()
    if stride != 1 or in_ch != out_ch:
      self.shortcut = nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),\
        nn.BatchNorm2d(out_ch)
      )
    
  def forward(self, x):
    out = F.relu(self.bn1(self.conv1(x)))
    out = F.relu(self.bn2(self.conv2(out)))
    out = self.bn3(self.conv3(out))
    return F.relu(out + self.shortcut(x))
