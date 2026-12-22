# %%
import numpy as np
from sklearn.ensemble import IsolationForest
rng = np.random.default_rng(0)
normal = rng.normal([50, 3], [4, 0.4], (500, 2))                 # temperature, vibration
odd = np.array([[50, 6.0], [75, 3.0], [58, 2.0]])
det = IsolationForest(contamination=0.01, random_state=0).fit(normal)
print("odd readings (-1 = anomaly):", det.predict(odd),
      " flagged among normal:", int((det.predict(normal) == -1).sum()))
z = np.abs((odd - normal.mean(axis=0)) / normal.std(axis=0))
print("largest z-score of each odd reading:", z.max(axis=1).round(1))
# %%
users, items, k = 60, 40, 3
true = rng.normal(size=(users, k)) @ rng.normal(size=(items, k)).T
seen = rng.random((users, items)) < 0.35                          # we only see 35% of ratings
obs = true + rng.normal(0, 0.3, true.shape)
P, Q = rng.normal(0, 0.1, (users, k)), rng.normal(0, 0.1, (items, k))
for _ in range(20):                                # alternate: solve users, then items
    for u in range(users):
        A = Q[seen[u]]
        P[u] = np.linalg.solve(A.T @ A + 0.3 * np.eye(k), A.T @ obs[u, seen[u]])
    for i in range(items):
        A = P[seen[:, i]]
        Q[i] = np.linalg.solve(A.T @ A + 0.3 * np.eye(k), A.T @ obs[seen[:, i], i])
rmse = lambda e: np.sqrt((e**2).mean())
print(f"unseen ratings: RMSE {rmse((P @ Q.T - true)[~seen]):.2f}, "
      f"guessing the average {rmse((obs[seen].mean() - true)[~seen]):.2f}")
# %%
t = np.arange(120)                                                # ten years of months
demand = 100 + 0.4 * t + 15 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 4, 120)
train, test = demand[:108], demand[108:]
naive = np.repeat(train[-1], 12)
seasonal = train[-12:]                                            # same month last year
A = lambda t: np.column_stack([np.ones(len(t)), t, np.sin(2*np.pi*t/12), np.cos(2*np.pi*t/12)])
linear = A(t[108:]) @ np.linalg.lstsq(A(t[:108]), train, rcond=None)[0]
for name, f in [("last value", naive), ("same month last year", seasonal),
                ("trend + season", linear)]:
    print(f"{name:22s} MAE {np.abs(f - test).mean():.1f}")
