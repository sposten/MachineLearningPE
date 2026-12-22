# %%
import numpy as np
from pumpdata import make_pumps
from pumplib import NUM, CAT, prep, cost, top_per_month
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline

df, _ = make_pumps()
months = np.array(sorted(df.month.unique()))
F, target = NUM + CAT, "fails_next_30d"
folds = [("2022-12", "2023-02", "2023-06"), ("2023-06", "2023-08", "2023-12"),
         ("2023-12", "2024-02", "2024-05")]            # train up to, test from, test to

def walk_forward(model, features=F):
    out = []
    for upto, start, end in folds:
        a, b = df[df.month <= upto], df[(df.month >= start) & (df.month <= end)]
        p = model.fit(a[features], a[target]).predict_proba(b[features])[:, 1]
        y = b[target]
        out.append([roc_auc_score(y, p), average_precision_score(y, p), log_loss(y, p)])
    return np.mean(out, axis=0)

models = {
    "logistic regression": make_pipeline(prep(), LogisticRegression(alpha=10, max_iter=1000)),
    "random forest": make_pipeline(prep(), RandomForestClassifier(
        400, min_samples_leaf=20, n_jobs=4, random_state=0)),
    "gradient boosting": make_pipeline(prep(), HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=80, max_leaf_nodes=6, min_samples_leaf=60, random_state=0)),
}
print("                       AUC    AP     log loss")
for name, m in models.items():
    print(f"{name:20s} {walk_forward(m).round(3)}")
# %%
train = df[df.month <= "2024-05"]
valid = df[(df.month >= "2024-07") & (df.month <= "2024-11")]
y = valid[target]
for name, m in models.items():
    p = m.fit(train[F], train[target]).predict_proba(valid[F])[:, 1]
    visit = top_per_month(valid.month, p)
    print(f"{name:20s} caught {y[visit].sum():2d} of {y.sum()}   "
          f"cost per month ${cost(y, visit) / 5:,.0f}")
