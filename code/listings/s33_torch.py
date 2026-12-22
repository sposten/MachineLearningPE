# %%
import torch
from torch import nn
from digits_data import Xtr, Xva, Xte, ytr, yva, yte        # the same split as Section 32

torch.manual_seed(0)
T = lambda a: torch.tensor(a, dtype=torch.float32)
Y = lambda a: torch.tensor(a)
model = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
loss_fn = nn.CrossEntropyLoss()                          # wants raw scores, not probabilities

best, best_state, wait = float("inf"), None, 0
for epoch in range(200):
    model.train()
    for batch in torch.randperm(len(Xtr)).split(32):
        opt.zero_grad()
        loss_fn(model(T(Xtr[batch])), Y(ytr[batch])).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        v = loss_fn(model(T(Xva)), Y(yva)).item()
    if v < best - 1e-4:
        best, wait = v, 0
        best_state = {k: t.clone() for k, t in model.state_dict().items()}
    elif (wait := wait + 1) == 10:                        # ten epochs without progress: stop
        break
model.load_state_dict(best_state)
acc = lambda X, y: (model(T(X)).argmax(1) == Y(y)).float().mean().item()
print(f"stopped after epoch {epoch + 1}, best validation loss {best:.3f}")
print(f"parameters {sum(p.numel() for p in model.parameters())}, "
      f"validation accuracy {acc(Xva, yva):.3f}")
# %%
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):           # Section 32's file prints as it runs
    from s32_numpy_net import Net
net = Net(64, 32, 10, seed=5)
twin = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10)).double()
with torch.no_grad():
    for layer, W, b in [(twin[0], "W1", "b1"), (twin[2], "W2", "b2")]:
        layer.weight.copy_(torch.tensor(net.p[W].T)); layer.bias.copy_(torch.tensor(net.p[b]))
net.loss(Xtr[:50], ytr[:50])
loss_fn(twin(torch.tensor(Xtr[:50])), Y(ytr[:50])).backward()
diff = abs(net.backward(ytr[:50])["W1"].T - twin[0].weight.grad.numpy()).max()
print(f"largest gap between our gradient and PyTorch's: {diff:.1e}")
