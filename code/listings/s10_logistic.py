# %%
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

p = np.array([0.9, 0.6, 0.2])                 # three predictions
y = np.array([1, 0, 1])                       # what happened
print("loss per row:", (-(y * np.log(p) + (1 - y) * np.log(1 - p))).round(3))
# %%
class LogReg:
    def __init__(self, lr=0.5, steps=3000, alpha=1.0):
        self.lr, self.steps, self.alpha = lr, steps, alpha

    def fit(self, X, y):
        n, d = X.shape
        self.w, self.b = np.zeros(d), 0.0
        for _ in range(self.steps):
            err = sigmoid(X @ self.w + self.b) - y          # prediction minus truth
            self.w -= self.lr * (X.T @ err + self.alpha * self.w) / n
            self.b -= self.lr * err.mean()                  # intercept isn't penalized
        return self

    def predict_proba(self, X):
        return sigmoid(X @ self.w + self.b)
# %%
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
X = rng.normal(size=(500, 2))
y = (rng.random(500) < sigmoid(1.5 * X[:, 0] - 1.0 * X[:, 1] - 0.5)).astype(int)

mine = LogReg().fit(X, y)
theirs = LogisticRegression(alpha=1.0).fit(X, y)
print("mine:   ", mine.w.round(3), round(mine.b, 3))
print("sklearn:", theirs.coef_[0].round(3), theirs.intercept_[0].round(3))
print("odds ratio for x0:", np.exp(mine.w[0]).round(2))
