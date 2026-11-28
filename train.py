import torch, torch.nn as nn, torch.nn.functional as F

device = 'cuda' if torch.cuda.is_available() else 'cpu'
@torch.no_grad()
def evaluate(model, dl):
  model.eval()
  loss, correct , n = 0.0, 0, 0
  for x, y in dl:
    x, y = x.to(device), y.to(device)
    out = model(x)
    loss += F.cross_entropy(out, y, reduction='sum').item()
    correct += (out.argmax(1) == y).sum().item()
    n += len(y)
  return loss / n, correct / n
 