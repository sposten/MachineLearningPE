# %%
import numpy as np

def rbf(q, k, width=1.0):
    return np.exp(-((q[:, None] - k) ** 2) / (2 * width**2))
x, y = np.array([1.0, 2.0, 3.0, 6.0]), np.array([10.0, 12.0, 15.0, 30.0])
s = rbf(np.array([2.5]), x)
print("soft nearest neighbors at 2.5:", ((s / s.sum()) @ y).round(2))
# %%
def attention(Q, K, V):
    scores = Q @ K.T / np.sqrt(K.shape[1])               # how well does each query match each key?
    w = np.exp(scores - scores.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)                    # turn scores into shares of attention
    return w @ V, w

keys   = np.array([[4.0, 0.0], [0.0, 4.0], [3.0, 0.5]])  # three items, two traits each
values = np.array([[10.0], [20.0], [30.0]])
out, w = attention(np.array([[2.0, 0.0]]), keys, values)
print("weights:", w.round(3), " answer:", out.round(2))
