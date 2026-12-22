# %%
import numpy as np

hours = np.array([1.0, 2.0, 3.0, 4.0, 5.0])       # x: job size
cost  = np.array([3.1, 4.9, 7.2, 8.8, 11.0])      # y: what it cost
w = ((hours - hours.mean()) * (cost - cost.mean())).sum() / ((hours - hours.mean())**2).sum()
b = cost.mean() - w * hours.mean()
resid = cost - (w * hours + b)
print(f"w = {w:.2f}, b = {b:.2f}, MSE = {(resid**2).mean():.4f}")
# %%
rng = np.random.default_rng(0)
n = 200
X = np.column_stack([rng.uniform(50, 250, n),      # floor area, square meters
                     rng.uniform(0, 60, n)])       # building age, years
y = 40 + 1.5 * X[:, 0] - 0.8 * X[:, 1] + rng.normal(0, 20, n)    # the true rule + noise

A = np.column_stack([np.ones(n), X])               # a column of ones for the intercept
theta, *_ = np.linalg.lstsq(A, y, rcond=None)
print("lstsq:  ", theta.round(3))

from sklearn.linear_model import LinearRegression
lr = LinearRegression().fit(X, y)
print("sklearn:", np.r_[lr.intercept_, lr.coef_].round(3))
