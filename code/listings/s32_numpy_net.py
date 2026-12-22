# %%
import numpy as np

class Net:
    """One hidden layer, ReLU, softmax output, cross-entropy loss."""
    def __init__(self, d_in, d_hidden, d_out, seed=0):
        rng = np.random.default_rng(seed)
        self.p = {"W1": rng.normal(0, np.sqrt(2 / d_in), (d_in, d_hidden)),
                  "b1": np.zeros(d_hidden),
                  "W2": rng.normal(0, np.sqrt(1 / d_hidden), (d_hidden, d_out)),
                  "b2": np.zeros(d_out)}

    def forward(self, X):
        p = self.p
        self.X = X
        self.z = X @ p["W1"] + p["b1"]                 # weighted sums
        self.h = np.maximum(self.z, 0)                 # ReLU: keep the positive part
        s = self.h @ p["W2"] + p["b2"]                 # one score per class
        e = np.exp(s - s.max(axis=1, keepdims=True))
        self.prob = e / e.sum(axis=1, keepdims=True)   # softmax: scores to probabilities
        return self.prob

    def loss(self, X, y):
        return -np.log(self.forward(X)[np.arange(len(y)), y]).mean()

    def backward(self, y):
        n = len(y)
        ds = self.prob.copy()
        ds[np.arange(n), y] -= 1                       # dLoss/dscores = prob - truth
        ds /= n
        dz = (ds @ self.p["W2"].T) * (self.z > 0)      # back through W2, then the ReLU
        return {"W2": self.h.T @ ds, "b2": ds.sum(axis=0),
                "W1": self.X.T @ dz, "b1": dz.sum(axis=0)}
# %%
rng = np.random.default_rng(1)
X, y = rng.normal(size=(6, 4)), rng.integers(0, 3, 6)
net = Net(4, 5, 3)
net.loss(X, y)
g = net.backward(y)
worst = 0
for name, W in net.p.items():
    for i in np.ndindex(W.shape):
        old, eps = W[i], 1e-5
        W[i] = old + eps; up = net.loss(X, y)
        W[i] = old - eps; down = net.loss(X, y)
        W[i] = old
        num = (up - down) / (2 * eps)
        worst = max(worst, abs(num - g[name][i]) / max(1e-8, abs(num) + abs(g[name][i])))
print(f"checked {sum(W.size for W in net.p.values())} gradients, worst relative error {worst:.1e}")
# %%
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
X, y = load_digits(return_X_y=True)
X = X / 16.0                                           # pixels run 0-16; scale to 0-1
A, Xte, a, yte = train_test_split(X, y, test_size=360, random_state=0, stratify=y)
Xtr, Xva, ytr, yva = train_test_split(A, a, test_size=300, random_state=0, stratify=a)

net, rng = Net(64, 32, 10), np.random.default_rng(0)
for epoch in range(1, 61):
    order = rng.permutation(len(Xtr))
    for i in range(0, len(Xtr), 32):                   # mini-batches of 32
        batch = order[i:i + 32]
        net.forward(Xtr[batch])
        for name, grad in net.backward(ytr[batch]).items():
            net.p[name] -= 0.2 * grad
    if epoch in (1, 5, 20, 60):
        acc = (net.forward(Xva).argmax(axis=1) == yva).mean()
        print(f"epoch {epoch:2d}: train loss {net.loss(Xtr, ytr):.3f}  "
              f"validation loss {net.loss(Xva, yva):.3f}  accuracy {acc:.3f}")
# %%
print("test accuracy:", (net.forward(Xte).argmax(axis=1) == yte).mean().round(3))
