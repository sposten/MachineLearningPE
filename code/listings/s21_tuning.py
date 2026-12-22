# %%
import numpy as np
from scipy.stats import loguniform, randint
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split

X, y = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
search = RandomizedSearchCV(
    HistGradientBoostingClassifier(random_state=0),
    {"learning_rate": loguniform(0.02, 0.3), "max_leaf_nodes": randint(4, 32),
     "min_samples_leaf": randint(5, 60), "l2_regularization": loguniform(1e-3, 10)},
    n_iter=25, scoring="neg_log_loss", random_state=0,
    cv=StratifiedKFold(5, shuffle=True, random_state=0)).fit(Xtr, ytr)
print({k: round(float(v), 3) for k, v in search.best_params_.items()})
print("best CV log loss:", round(-search.best_score_, 3), " held-out log loss:", round(-search.score(Xte, yte), 3))
# %%
rng = np.random.default_rng(0)
truth = rng.integers(0, 2, 200)
scores = [(rng.integers(0, 2, 200) == truth).mean() for _ in range(500)]     # 500 coin-flip "models"
print(f"best of 500 random guessers: {max(scores):.3f}")
