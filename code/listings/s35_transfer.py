# %%
import numpy as np, torch
from torch import nn
from digits_data import Xtr, Xva, Xte, ytr, yva, yte

T = lambda a: torch.tensor(a, dtype=torch.float32).view(-1, 1, 8, 8)
def body():
    return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten())

def fit(params, forward, x, y, epochs):
    opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=1e-2)
    for _ in range(epochs):
        for b in torch.randperm(len(x)).split(32):
            opt.zero_grad()
            nn.functional.cross_entropy(forward(x[b]), y[b]).backward()
            opt.step()

torch.manual_seed(0)
old, new = ytr < 7, ytr >= 7                             # 7, 8, 9 are the "new" task
features, head = body(), nn.Linear(128, 7)
fit([*features.parameters(), *head.parameters()], lambda x: head(features(x)),
    T(Xtr[old]), torch.tensor(ytr[old]), 40)

xn, yn = T(Xtr[new]), torch.tensor(ytr[new] - 7)
xv, yv = T(Xva[yva >= 7]), torch.tensor(yva[yva >= 7] - 7)
for shots in (2, 5, 20):
    frozen, scratch = [], []
    for seed in range(10):
        torch.manual_seed(seed)
        mix = torch.randperm(len(yn))
        pick = torch.cat([mix[yn[mix] == c][:shots] for c in range(3)])      # a few of each digit
        with torch.no_grad():
            f_tr, f_va = features(xn[pick]), features(xv)          # frozen body = feature maker
        h = nn.Linear(128, 3)
        fit(h.parameters(), h, f_tr, yn[pick], 200)
        frozen.append((h(f_va).argmax(1) == yv).float().mean().item())
        b, h2 = body(), nn.Linear(128, 3)
        fit([*b.parameters(), *h2.parameters()], lambda x: h2(b(x)), xn[pick], yn[pick], 200)
        scratch.append((h2(b(xv)).argmax(1) == yv).float().mean().item())
    print(f"{shots:2d} examples per class: reuse the body {np.mean(frozen):.3f}   "
          f"from scratch {np.mean(scratch):.3f}")
# %%
with torch.no_grad():
    E = nn.functional.normalize(features(T(Xtr)), dim=1)
    q = nn.functional.normalize(features(T(Xva)), dim=1)
near = (q @ E.T).argmax(dim=1).numpy()                   # most similar training image, by cosine
hit = ytr[near] == yva
print(f"nearest neighbor shares the digit: {hit[yva < 7].mean():.3f} for 0-6, "
      f"{hit[yva >= 7].mean():.3f} for the never-trained 7-9")
unit = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)
raw = unit(Xva) @ unit(Xtr).T
hit = ytr[raw.argmax(axis=1)] == yva
print(f"the same test on raw pixels:       {hit[yva < 7].mean():.3f} for 0-6, "
      f"{hit[yva >= 7].mean():.3f} for 7-9")
