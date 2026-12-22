# %%
import numpy as np
from pumpdata import make_pumps
from pumplib import NUM, CAT, prep
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

df, _ = make_pumps()
F, target = NUM + CAT, "fails_next_30d"
fit_on, test = df[df.month <= "2024-11"], df[df.month >= "2025-01"]
model = make_pipeline(prep(), LogisticRegression(alpha=10, max_iter=1000))
model.fit(fit_on[F], fit_on[target])
names, w = model[0].get_feature_names_out(), model[-1].coef_[0]
for i in np.argsort(-abs(w))[:6]:
    print(f"{names[i]:32s} {w[i]:+.2f}   odds x {np.exp(w[i]):.2f}")
# %%
row = test.iloc[[model.predict_proba(test[F])[:, 1].argmax()]]      # the riskiest row of 2025
parts = model[0].transform(row)[0] * w
print("pump", row.pump_id.item(), row.month.item(),
      "risk", model.predict_proba(row[F])[0, 1].round(2))
for i in np.argsort(-abs(parts))[:4]:
    print(f"   {names[i]:32s} {parts[i]:+.2f}")
print("a pump with average readings:", round(1 / (1 + np.exp(-model[-1].intercept_[0])), 3))
# %%
rng = np.random.default_rng(0)
a = rng.normal(size=2000); twin = a + rng.normal(0, 0.05, 2000); junk = rng.normal(size=2000)
X, y = np.column_stack([a, twin, junk]), (a + rng.normal(0, 0.5, 2000) > 0).astype(int)
from sklearn.ensemble import RandomForestClassifier
for cols, label in [([0, 2], "without the twin"), ([0, 1, 2], "with the twin   ")]:
    m = RandomForestClassifier(200, min_samples_leaf=5, random_state=0, n_jobs=4)
    m.fit(X[:1000, cols], y[:1000])
    imp = permutation_importance(m, X[1000:, cols], y[1000:], random_state=0)
    print(label, imp.importances_mean.round(3))
