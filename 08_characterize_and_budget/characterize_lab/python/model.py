"""
model.py -- Model M and helpers shared by every script in this lab.

Model M is a small Fashion-MNIST classifier built so that every class of
operator shows up in its profile, not just convolutions:

    1x32x32
    stem   Conv 3x3 s2, 1->8,  ReLU            -> 8x16x16    MAC-heavy
    down   Conv 3x3 s2, 8->16, ReLU            -> 16x8x8     MAC-heavy
    res    Conv 3x3 16->16, ReLU, Conv 3x3 16->16,
           + skip                              -> 16x8x8     MAC-heavy + elementwise add
    gate   average over HxW -> FC 16->8 -> ReLU -> FC 8->16 -> sigmoid,
           x * gate (per channel)              -> 16x8x8     transcendental + elementwise mul
    head   average over HxW -> FC 16->10 -> softmax -> 10    MAC + transcendental

The residual block is the "pre-activation" form (no ReLU after the add,
as in ResNet v2). The gate is a squeeze-and-excitation block: the network
learns to scale each channel by a number in (0, 1) computed from the
whole image. The softmax turns the 10 class scores into probabilities.

In fp32, ExecuTorch also inserts a weight transpose (permute_copy) in
front of each FC layer: data movement nobody wrote in the model.
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT_DIR = os.path.join(LAB_DIR, "checkpoints")
CHECKPOINT = os.path.join(CHECKPOINT_DIR, "model_m.pt")
PTE_DIR = os.path.join(LAB_DIR, "pte")
GENERATED_DIR = os.path.join(LAB_DIR, "generated")
RESULTS_DIR = os.path.join(LAB_DIR, "results")


class ModelM(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(1, 8, 3, stride=2, padding=1)
        self.down = nn.Conv2d(8, 16, 3, stride=2, padding=1)
        self.res1 = nn.Conv2d(16, 16, 3, padding=1)
        self.res2 = nn.Conv2d(16, 16, 3, padding=1)
        self.gate_fc1 = nn.Linear(16, 8)
        self.gate_fc2 = nn.Linear(8, 16)
        self.head = nn.Linear(16, 10)

    def logits(self, x):
        """Everything but the final softmax; training uses this."""
        x = torch.relu(self.stem(x))                        # 8x16x16
        x = torch.relu(self.down(x))                        # 16x8x8
        x = x + self.res2(torch.relu(self.res1(x)))         # residual add
        # Averages over HxW are written as adaptive average pooling.
        # x.mean(dim=(2, 3)) is the same function, but the int8 lowering
        # only converts the pooling form to a CMSIS-NN kernel.
        g = F.adaptive_avg_pool2d(x, 1).flatten(1)          # 16
        g = torch.sigmoid(self.gate_fc2(torch.relu(self.gate_fc1(g))))
        x = x * g.view(-1, 16, 1, 1)                        # per-channel gate
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)          # 16
        return self.head(x)                                 # 10 class scores

    def forward(self, x):
        return torch.softmax(self.logits(x), dim=1)         # 10 probabilities


def load_model() -> ModelM:
    m = ModelM()
    m.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
    return m.eval()


# One row per layer: (name, op class, MACs, output elements, parameters).
# MACs for a conv: out_H * out_W * out_C * (k*k*in_C). For FC: in * out.
# Elementwise ops count one "op" per output element and zero MACs.
LAYERS = [
    ("stem conv 3x3 s2 1->8",  "MAC-heavy",      16 * 16 * 8 * 9 * 1,  8 * 16 * 16, 8 * 9 + 8),
    ("stem ReLU",              "elementwise",    0,                    8 * 16 * 16, 0),
    ("down conv 3x3 s2 8->16", "MAC-heavy",      8 * 8 * 16 * 9 * 8,   16 * 8 * 8,  16 * 72 + 16),
    ("down ReLU",              "elementwise",    0,                    16 * 8 * 8,  0),
    ("res1 conv 3x3 16->16",   "MAC-heavy",      8 * 8 * 16 * 9 * 16,  16 * 8 * 8,  16 * 144 + 16),
    ("res1 ReLU",              "elementwise",    0,                    16 * 8 * 8,  0),
    ("res2 conv 3x3 16->16",   "MAC-heavy",      8 * 8 * 16 * 9 * 16,  16 * 8 * 8,  16 * 144 + 16),
    ("residual add",           "elementwise",    0,                    16 * 8 * 8,  0),
    ("gate average",           "elementwise",    0,                    16,          0),
    ("gate FC 16->8, ReLU",    "MAC-heavy",      16 * 8,               8,           16 * 8 + 8),
    ("gate FC 8->16",          "MAC-heavy",      8 * 16,               16,          8 * 16 + 16),
    ("gate sigmoid",           "transcendental", 0,                    16,          0),
    ("gate multiply",          "elementwise",    0,                    16 * 8 * 8,  0),
    ("head average",           "elementwise",    0,                    16,          0),
    ("head FC 16->10",         "MAC-heavy",      16 * 10,              10,          16 * 10 + 10),
    ("head softmax",           "transcendental", 0,                    10,          0),
]


def total_macs() -> int:
    return sum(r[2] for r in LAYERS)


def total_params() -> int:
    return sum(r[4] for r in LAYERS)


if __name__ == "__main__":
    m = ModelM()
    n = sum(p.numel() for p in m.parameters())
    assert n == total_params(), (n, total_params())
    print(f"{'layer':<26}{'class':<16}{'MACs':>9}{'out elems':>11}{'params':>8}")
    for name, cls, macs, elems, params in LAYERS:
        print(f"{name:<26}{cls:<16}{macs:>9,}{elems:>11,}{params:>8,}")
    print(f"{'total':<42}{total_macs():>9,}{'':>11}{total_params():>8,}")
    print(f"output shape: {tuple(m(torch.zeros(1, 1, 32, 32)).shape)}")
