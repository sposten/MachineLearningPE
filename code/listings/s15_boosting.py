# %%
import numpy as np
from sklearn.tree import DecisionTreeRegressor

rng = np.random.default_rng(0)
x = np.sort(rng.uniform(0, 6, 300))[:, None]
y = np.sin(x[:, 0]) + 0.3 * x[:, 0] + rng.normal(0, 0.2, 300)

pred, lr = np.full(300, y.mean()), 0.1            # start with the dumbest guess
for step in range(1, 201):
    tree = DecisionTreeRegressor(max_depth=2).fit(x, y - pred)     # fit what's left over
    pred += lr * tree.predict(x)                                   # take a small step
    if step in (1, 10, 50, 200):
        print(f"{step:3d} trees: training RMSE {np.sqrt(((y - pred) ** 2).mean()):.3f}")
# %%
from sklearn.datasets import make_friedman1
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

X, y = make_friedman1(4000, n_features=10, noise=1.0, random_state=0)     # curvy, synthetic
Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0)
models = {
    "linear regression": LinearRegression(),
    "random forest": RandomForestRegressor(300, random_state=0, n_jobs=4),
    "sklearn HistGB": HistGradientBoostingRegressor(random_state=0),
    "XGBoost": XGBRegressor(n_estimators=2000, learning_rate=0.05, max_depth=3,
                            early_stopping_rounds=50, n_jobs=4, random_state=0),
}
Xf, Xv, yf, yv = train_test_split(Xtr, ytr, test_size=0.2, random_state=0)
for name, m in models.items():
    if name == "XGBoost":
        m.fit(Xf, yf, eval_set=[(Xv, yv)], verbose=False)      # stops when Xv stops improving
    else:
        m.fit(Xtr, ytr)
    print(f"{name:18s} test RMSE {np.sqrt(((m.predict(Xte) - yte) ** 2).mean()):.3f}")
print("trees XGBoost kept:", models["XGBoost"].best_iteration + 1)
