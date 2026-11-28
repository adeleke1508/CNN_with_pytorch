import torch 
from torchvision import datasets, transforms as T
from torch.utils.data import DataLoader, random_split
import numpy as np 

mean , std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
train_tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
                      T.ToTensor(), T.Normalize(mean, std)])
eval_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

full_train = datasets.CIFAR10(root='./data', train=True, download=True, transform=train_tf)
full_val = datasets.CIFAR10(root='./data', train=True, download=True, transform=eval_tf)
test_set = datasets.CIFAR10(root='./data', train=False, download=True, transform=eval_tf) 

g = torch.Generator().manual_seed(42)
perm = torch.randperm(50000, generator=g)
train_set = torch.utils.data.Subset(full_train, perm[5000:])
val_set = torch.utils.data.Subset(full_val, perm[:5000])

train_dl = DataLoader(train_set, batch_size=128, shuffle=True)
val_dl = DataLoader(val_set, batch_size=256, num_workers=2)
test_dl = DataLoader(test_set, batch_size=256, num_workers=2)