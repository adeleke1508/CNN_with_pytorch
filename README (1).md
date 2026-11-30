# CNN on CIFAR-10: From Scratch (NumPy/CuPy) vs PyTorch

A convolutional neural network for CIFAR-10 image classification, built twice:

1. **From scratch** in NumPy (GPU-accelerated with CuPy): every layer, the loss, the optimizers, and the training loop are hand-written, with forward and backward passes verified by numerical gradient checking.
2. **In PyTorch** as a reference implementation with BatchNorm, a one-cycle LR schedule, and standard augmentation.

The goal was to understand what a CNN is doing at the level of each gradient, then see how far the same ideas go with a modern framework.

## Results

| Model | Val acc | Test acc |
|---|---|---|
| From-scratch CNN (2 conv blocks, augmentation, LR decay) | 76.3% | _[fill in]_ |
| PyTorch CNN (6 conv layers + BatchNorm + Dropout, one-cycle LR) | _[fill in]_ | **90.4%** (loss 0.290) |

Test accuracy was measured once per model, after choosing the checkpoint on the validation split.

_[Add figures: training curves, confusion matrix, misclassified examples]_

```
assets/
├── curves_scratch.png
├── curves_pytorch.png
└── confusion_matrix.png
```

## Dataset

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html): 60,000 32×32 RGB images in 10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck).

- Split: 45,000 train / 5,000 validation (fixed seed) / 10,000 test
- Per-channel normalization using training-set statistics only
- Training augmentation: random crop (padding 4) and horizontal flip; none on val/test

## Repository structure

```
.
├── cnn_scratch/
│   ├── data_preprocessing.py   # loading, normalization, train/val/test split
│   ├── utils.py                # im2col / col2im, gradient checking
│   ├── layers.py               # Conv2D, BatchNorm2D, MaxPool2D, ReLU, Dropout, Flatten, Dense
│   ├── losses.py               # Softmax + cross-entropy
│   ├── optimizers.py           # SGD (momentum, weight decay), Adam
│   ├── model.py                # Sequential container with train/eval modes
│   ├── train.py                # training loop, augmentation, evaluation
│   └── notebook.ipynb          # experiments
├── pytorch/
│   └── cnn_pytorch.ipynb       # PyTorch implementation
├── assets/                     # figures used in this README
├── requirements.txt
└── README.md
```

## From-scratch implementation

**Layers** (each with `forward` and `backward`):
- `Conv2D` implemented with **im2col**, turning convolution into one matrix multiply
- `MaxPool2D` using a reshape trick, with gradient routed to the max positions
- `BatchNorm2D` with running statistics for inference
- `Dropout` (inverted), `ReLU`, `Flatten`, `Dense`
- `SoftmaxCrossEntropy` with the combined gradient `(probs - one_hot) / N`

**Training**
- Mini-batch SGD with momentum and weight decay; Adam also implemented
- He initialization
- Step LR decay, data augmentation, best-checkpoint restoration by validation loss
- GPU support via CuPy through a single `xp` backend switch (NumPy on CPU, CuPy on GPU)

**Verification**
- Numerical gradient checks for every layer (relative error ~1e-8 for `Conv2D` on float64)
- Overfit test on 100 images: reaches 100% accuracy and near-zero loss, confirming the whole forward/backward/optimizer path works

## PyTorch implementation

```
[Conv 3x3 → BN → ReLU] ×2 (32 ch)  → MaxPool
[Conv 3x3 → BN → ReLU] ×2 (64 ch)  → MaxPool
[Conv 3x3 → BN → ReLU] ×2 (128 ch) → MaxPool
Flatten → Dropout(0.3) → Linear(2048, 128) → ReLU → Dropout(0.3) → Linear(128, 10)
```

~551k parameters. Trained for 30 epochs with SGD (Nesterov momentum 0.9, weight decay 5e-4), batch size 128, and a one-cycle LR schedule (max LR 0.1).

## Getting started

```bash
git clone https://github.com/adeleke1508/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
```

CIFAR-10 downloads automatically via `torchvision` on first run.

**From-scratch model:** open `cnn_scratch/notebook.ipynb`. Set `USE_GPU=1` in the environment before importing the modules to use CuPy (for example on a Colab GPU runtime); run with `USE_GPU=0` for CPU and for gradient checks, which need float64.

**PyTorch model:** open `pytorch/cnn_pytorch.ipynb` and run all cells.

## Lessons learned

- **Always gradient-check.** Numerical checks on each layer caught implementation errors before they became training mysteries.
- **Overfit a tiny subset first.** If a model can't reach ~0 loss on 100 images, no amount of tuning on the full set will help.
- **Train/eval mode matters.** Evaluating with dropout still active dropped test accuracy from ~76% to ~52%. The mode switch now lives inside `evaluate()` so no call site can forget it.
- **Augmentation beat bigger models.** On 10k images the first model hit 87% train vs 57% val; training on the full set with random crop and flip closed most of that gap.
- **Framework vs scratch.** BatchNorm, a deeper conv stack, and a one-cycle schedule account for most of the jump from ~76% to ~90%.

## Possible next steps

- ResNet-style skip connections
- Cutout / MixUp and label smoothing
- Fine-tuning a pretrained ResNet-18
- Per-class error analysis

## Requirements

- Python 3.9+
- NumPy, Matplotlib, scikit-learn
- PyTorch and torchvision
- CuPy (optional, for the GPU-accelerated from-scratch model)

## Author

**Ismail Khaleed Ayobami**
[GitHub](https://github.com/adeleke1508) · [LinkedIn](https://linkedin.com/in/khaleed-ismail-272089299)

## License

MIT (or choose another and add a `LICENSE` file)
