# %%
import numpy as np
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
Xc = X - X.mean(axis=0)
U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
share = S**2 / (S**2).sum()
print("first five components explain:", share[:5].round(3))
print("components for 90% of the variance:",
      int(np.searchsorted(share.cumsum(), 0.90)) + 1, "of 64")

from sklearn.decomposition import PCA
print("sklearn agrees:", np.allclose(PCA(5).fit(X).explained_variance_ratio_, share[:5]))
# %%
from sklearn.manifold import TSNE
noise = np.random.default_rng(0).normal(size=(300, 20))          # one shapeless blob
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
for perp in (5, 30):
    Z = TSNE(perplexity=perp, random_state=0).fit_transform(noise)
    lab = KMeans(6, n_init=10, random_state=0).fit_predict(Z)
    print(f"perplexity {perp}: silhouette of 6 'clusters' "
          f"in the picture {silhouette_score(Z, lab):.2f}, "
          f"in the real data {silhouette_score(noise, lab):.2f}")
