# %%
import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score, silhouette_score

def kmeans(X, k, steps=20, seed=0):
    rng = np.random.default_rng(seed)
    centers = X[rng.choice(len(X), k, replace=False)]
    for _ in range(steps):
        label = ((X[:, None] - centers) ** 2).sum(axis=2).argmin(axis=1)          # join nearest center
        centers = np.array([X[label == j].mean(axis=0) for j in range(k)])        # move to the middle
    return label, centers

X, true = make_blobs(300, centers=[[0, 0], [5, 1], [2, 5]], random_state=0)
label, centers = kmeans(X, 3)
print("centers:", centers.round(1).tolist(), " match with truth:", round(adjusted_rand_score(true, label), 3))
# %%
for k in range(2, 7):
    m = KMeans(k, n_init=10, random_state=0).fit(X)
    print(k, "inertia", round(m.inertia_), " silhouette", round(silhouette_score(X, m.labels_), 3))
# %%
M, t = make_moons(400, noise=0.06, random_state=0)
print("moons, k-means:", round(adjusted_rand_score(t, KMeans(2, n_init=10, random_state=0).fit_predict(M)), 2),
      " DBSCAN:", round(adjusted_rand_score(t, DBSCAN(eps=0.2).fit_predict(M)), 2))
