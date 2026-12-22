# %%
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

rng = np.random.default_rng(3)
truth = lambda x: np.sin(1.5 * np.pi * x)
x_tr, x_te = rng.uniform(0, 1, 20), rng.uniform(0, 1, 500)
y_tr = truth(x_tr) + rng.normal(0, 0.25, 20)
y_te = truth(x_te) + rng.normal(0, 0.25, 500)

def rmse(degree, model):
    m = make_pipeline(PolynomialFeatures(degree, include_bias=False), StandardScaler(), model)
    m.fit(x_tr[:, None], y_tr)
    err = lambda x, y: np.sqrt(((m.predict(x[:, None]) - y) ** 2).mean())
    return err(x_tr, y_tr), err(x_te, y_te)

for d in (1, 3, 6, 12):
    print(f"degree {d:2d}: train {rmse(d, LinearRegression())[0]:.3f}  test {rmse(d, LinearRegression())[1]:.3f}")
# %%
for alpha in (1e-6, 1e-3, 0.1, 10, 1000):
    tr, te = rmse(12, Ridge(alpha=alpha))
    print(f"degree 12, alpha {alpha:g}: train {tr:.3f}  test {te:.3f}")
# %%
from sklearn.linear_model import Lasso
X = rng.normal(size=(120, 10))
y = 3 * X[:, 0] - 2 * X[:, 3] + rng.normal(0, 1, 120)       # 8 of 10 columns are junk
print("ridge:", Ridge(alpha=10).fit(X, y).coef_.round(2))
print("lasso:", Lasso(alpha=0.2).fit(X, y).coef_.round(2))
