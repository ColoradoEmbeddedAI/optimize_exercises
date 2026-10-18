"""
train.py -- train Model M on Fashion-MNIST.

    python3 python/train.py              # 15 epochs, a few minutes on a laptop CPU
    python3 python/train.py --epochs 2   # quick smoke test

Writes checkpoints/model_m.pt. The checkpoint is provided, so this is only
needed to reproduce it. Accuracy is not the point of this lab; a trained
model just makes the board's predictions checkable against the laptop's.
"""

import argparse
import os

import torch
import torch.nn as nn

from data import loaders
from model import CHECKPOINT, CHECKPOINT_DIR, ModelM

torch.set_num_threads(6)


def evaluate(model: nn.Module, loader) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            correct += (model(x).argmax(1) == y).sum().item()
            total += len(y)
    return correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=3e-3)
    args = ap.parse_args()

    torch.manual_seed(0)
    train, val, test = loaders()
    model = ModelM()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(train))
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for x, y in train:
            opt.zero_grad()
            loss = loss_fn(model.logits(x), y)   # the softmax is inside the loss
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item() * len(y)
        print(f"epoch {epoch + 1:2d}/{args.epochs}  train_loss={running / len(train.dataset):.4f}  "
              f"val_acc={evaluate(model, val):.4f}", flush=True)
    print(f"test accuracy: {evaluate(model, test):.4f}")
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINT)
    print(f"saved {CHECKPOINT}")


if __name__ == "__main__":
    main()
