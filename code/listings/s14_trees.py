# %%
import numpy as np

def gini(y):
    p = y.mean()
    return 2 * p * (1 - p)

def best_split(x, y):
    best = (None, gini(y))
    for cut in (np.unique(x)[1:] + np.unique(x)[:-1]) / 2:      # midpoints between values
        left, right = y[x <= cut], y[x > cut]
        score = (len(left) * gini(left) + len(right) * gini(right)) / len(y)
        if score < best[1]:
            best = (cut, score)
    return best

vibration = np.array([1.8, 2.0, 2.4, 2.9, 3.1, 3.8, 4.4, 5.0])
failed    = np.array([0,   0,   0,   1,   0,   1,   1,   1])
cut, score = best_split(vibration, failed)
print(f"before: {gini(failed):.3f}   split at {cut:.2f} -> {score:.3f}")
# %%
from sklearn.datasets import make_moons
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = make_moons(1000, noise=0.3, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, random_state=0)
for name, m in [("tree, no limit ", DecisionTreeClassifier(random_state=0)),
                ("tree, depth 4  ", DecisionTreeClassifier(max_depth=4, random_state=0)),
                ("forest, 300    ", RandomForestClassifier(
                    300, min_samples_leaf=5, oob_score=True, random_state=0))]:
    m.fit(Xtr, ytr)
    print(name, f"train {m.score(Xtr, ytr):.3f}  test {m.score(Xte, yte):.3f}")
print(f"forest's own out-of-bag estimate: {m.oob_score_:.3f}")
