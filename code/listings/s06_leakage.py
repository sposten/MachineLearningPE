# %%
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(1)
X = rng.normal(size=(100, 5000))              # pure noise
y = rng.integers(0, 2, 100)                   # coin flips: nothing to learn

best = SelectKBest(f_classif, k=20).fit(X, y).transform(X)     # looked at ALL labels
wrong = cross_val_score(LogisticRegression(), best, y, cv=5)

pipe = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression())
right = cross_val_score(pipe, X, y, cv=5)     # selection redone inside each fold
print(f"select first, then cross-validate: {wrong.mean():.2f}")
print(f"select inside the pipeline:        {right.mean():.2f}")
