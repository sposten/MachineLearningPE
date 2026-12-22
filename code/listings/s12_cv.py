# %%
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
model = make_pipeline(StandardScaler(), LogisticRegression())

single = []
for seed in range(20):
    a, b, c, d = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    single.append(model.fit(a, c).score(b, d))
print(f"20 different single splits: lowest {min(single):.3f}, highest {max(single):.3f}")

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=0)
s = cross_val_score(model, X, y, cv=cv)
print(f"5-fold x 4 repeats: mean {s.mean():.3f}, spread (std) {s.std():.3f}")
# %%
from sklearn.model_selection import TimeSeriesSplit
for tr, te in TimeSeriesSplit(n_splits=3, gap=1).split(np.arange(13)):
    print("train", tr, "-> test", te)
