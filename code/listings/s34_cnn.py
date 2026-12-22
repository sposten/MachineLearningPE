# %%
import numpy as np
from digits_data import Xtr, Xva, Xte, ytr, yva, yte

def conv2d(img, kernel):
    k = kernel.shape[0]
    out = np.zeros((img.shape[0] - k + 1, img.shape[1] - k + 1))
    for r in range(out.shape[0]):
        for c in range(out.shape[1]):
            out[r, c] = (img[r:r + k, c:c + k] * kernel).sum()     # slide, multiply, add
    return out

img = np.zeros((5, 5)); img[:, 2:] = 1                    # dark left, bright right
edge = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
print(conv2d(img, edge))
# %%
import torch
from torch import nn
from sklearn.svm import SVC

T = lambda a: torch.tensor(a, dtype=torch.float32).view(-1, 1, 8, 8)
Y = torch.tensor

def make(kind):
    if kind == "cnn":
        return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Flatten(), nn.Dropout(0.3), nn.Linear(32 * 2 * 2, 10))
    return nn.Sequential(nn.Flatten(), nn.Linear(64, 85), nn.ReLU(), nn.Dropout(0.3),
                         nn.Linear(85, 10))

def train(kind, seed, epochs=40):
    torch.manual_seed(seed)
    m = make(kind)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-2)
    x, y = T(Xtr), Y(ytr)
    for _ in range(epochs):
        m.train()
        for b in torch.randperm(len(x)).split(32):
            opt.zero_grad()
            nn.functional.cross_entropy(m(x[b]), y[b]).backward()
            opt.step()
    return m.eval()

nudge = lambda a: torch.roll(T(a), 1, dims=3)             # shift every image one pixel right
for kind in ("mlp", "cnn"):
    ms = [train(kind, s) for s in range(5)]
    score = lambda x: np.mean([(m(x).argmax(1) == Y(yva)).float().mean().item() for m in ms])
    print(f"{kind}: {sum(p.numel() for p in ms[0].parameters())} parameters, "
          f"validation {score(T(Xva)):.3f}, shifted one pixel {score(nudge(Xva)):.3f}")
svm = SVC().fit(Xtr, ytr)
moved = nudge(Xva).reshape(-1, 64).numpy()
print(f"SVM: validation {svm.score(Xva, yva):.3f}, shifted one pixel {svm.score(moved, yva):.3f}")
# %%
cnn = train("cnn", 0)
pred = cnn(T(Xte)).argmax(1).numpy()
print(f"CNN test accuracy {(pred == yte).mean():.3f}: {(pred != yte).sum()} wrong of {len(yte)}")
bad = pred != yte
print("mistakes (truth -> guess):", *[f"{t}->{g}" for t, g in zip(yte[bad], pred[bad])])
