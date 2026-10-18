"""
train_variants.py -- fine-tune each Model M variant from Model M's weights.

    python3 python/train_variants.py              # mean, reluadd, attn: 3 epochs each from
                                                  # Model M; wide: 15 epochs from scratch
    python3 python/train_variants.py attn

Writes checkpoints/variant_<name>.pt, which model.load_variant() prefers.
The checkpoints are provided; this is only needed to reproduce them.
"""

import os
import sys

import torch
import torch.nn as nn

from data import loaders
from model import CHECKPOINT_DIR, VARIANTS, load_variant

torch.set_num_threads(6)


def evaluate(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            correct += (model(x).argmax(1) == y).sum().item()
            total += len(y)
    return correct / total


def main():
    names = sys.argv[1:] or [v for v in VARIANTS if v != "M"]
    train, val, test = loaders()
    for name in names:
        torch.manual_seed(0)
        if name == "wide":          # different shapes: nothing to reuse, train from scratch
            model, epochs, lr = VARIANTS[name](), 15, 3e-3
        else:
            model, epochs, lr = load_variant(name, prefer_finetuned=False), 3, 1e-3
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(train))
        loss_fn = nn.CrossEntropyLoss()
        for epoch in range(epochs):
            model.train()
            for x, y in train:
                opt.zero_grad()
                loss_fn(model.logits(x), y).backward()
                opt.step()
                sched.step()
            print(f"[{name}] epoch {epoch + 1}/{epochs} val_acc={evaluate(model, val):.4f}", flush=True)
        print(f"[{name}] test accuracy {evaluate(model, test):.4f}", flush=True)
        torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, f"variant_{name}.pt"))


if __name__ == "__main__":
    main()
