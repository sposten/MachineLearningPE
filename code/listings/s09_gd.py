# %%
import numpy as np

x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
y = np.array([3.1, 4.9, 7.2, 8.8, 11.0])

def grad(w, b):
    err = w * x + b - y
    return 2 * (err * x).mean(), 2 * err.mean()

def descend(lr, steps):
    w = b = 0.0
    for _ in range(steps):
        gw, gb = grad(w, b)
        w, b = w - lr * gw, b - lr * gb
    return w, b

for lr in (0.001, 0.05, 0.09):
    w, b = descend(lr, 500)
    print(f"lr={lr}: w={w:.3g}, b={b:.3g}")
# %%
eps, w, b = 1e-5, 0.7, -0.3
loss = lambda w, b: ((w * x + b - y) ** 2).mean()
numeric = (loss(w + eps, b) - loss(w - eps, b)) / (2 * eps)
print("by formula:", round(grad(w, b)[0], 6), " by nudging:", round(numeric, 6))
# %%
rng = np.random.default_rng(0)
X = np.column_stack([rng.uniform(50, 250, 200), rng.uniform(0, 60, 200)])
t = 40 + 1.5 * X[:, 0] - 0.8 * X[:, 1] + rng.normal(0, 20, 200)

def fit(F, lr, steps):
    A = np.column_stack([np.ones(len(F)), F])
    theta = np.zeros(A.shape[1])
    for _ in range(steps):
        theta -= lr * 2 / len(A) * A.T @ (A @ theta - t)
    return ((A @ theta - t) ** 2).mean()

best = fit((X - X.mean(0)) / X.std(0), 0.1, 200)
print(f"scaled,   200 steps:   MSE {best:.1f}")
# 3e-5 is about the largest rate that stays stable without scaling
print(f"unscaled, 200 steps:   MSE {fit(X, 3e-5, 200):.1f}")
print(f"unscaled, 20000 steps: MSE {fit(X, 3e-5, 20000):.1f}")
