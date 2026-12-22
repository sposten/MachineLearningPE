# %%
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, recall_score

rng = np.random.default_rng(0)
y = (rng.random(2000) < 0.04).astype(int)     # 4% of machines fail
X = np.zeros((2000, 1))                       # no information at all
lazy = DummyClassifier(strategy="most_frequent").fit(X, y)
pred = lazy.predict(X)
print("accuracy:", accuracy_score(y, pred), " failures caught:", recall_score(y, pred))
