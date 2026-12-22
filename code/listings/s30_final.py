# %%
import numpy as np
from pumpdata import make_pumps
from pumplib import NUM, CAT, P_STAR, prep, cost, top_per_month
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline

df, truth = make_pumps()
F, target = NUM + CAT, "fails_next_30d"
fit_on = df[df.month <= "2024-11"]                     # train + validation; choices are frozen
is_test = (df.month >= "2025-01").to_numpy()
test, y = df[is_test], df[is_test][target].to_numpy()
model = make_pipeline(prep(), LogisticRegression(alpha=10, max_iter=1000))
model.fit(fit_on[F], fit_on[target])
p = model.predict_proba(test[F])[:, 1]
print(f"AUC {roc_auc_score(y, p):.3f}  average precision {average_precision_score(y, p):.3f}  "
      f"base rate {y.mean():.3f}  Brier {brier_score_loss(y, p):.4f}  "
      f"mean prediction {p.mean():.3f}")
over = p > P_STAR                                      # the frozen plan
def rule(col, k): return top_per_month(test.month, test[col].fillna(0), k)
plans = {
    "visit nobody": np.zeros(len(y), bool),
    "20 highest vibration": rule("vibration_mm_s", 20),
    "30 highest vibration": rule("vibration_mm_s", 30),
    "30 longest since service": rule("months_since_service", 30),
    "model's top 20": top_per_month(test.month, p, 20),
    f"model, everything over {P_STAR:.3f}": over,
}
for name, v in plans.items():
    print(f"{name:32s} visits/month {v.sum() / 12:4.1f}  "
          f"caught {y[v].sum():3d} of {y.sum()}  cost/month ${cost(y, v) / 12:,.0f}")
per_month = np.bincount(test.month.dt.month, weights=over)[1:].astype(int)
print("model's visits, January to December:", per_month.tolist())
# %%
pumps = test.pump_id.to_numpy()
rows = {q: np.flatnonzero(pumps == q) for q in np.unique(pumps)}
def saving(plan, other, reps=2000):
    rng, out = np.random.default_rng(0), []
    for _ in range(reps):                              # resample whole pumps, not rows
        r = np.concatenate([rows[q] for q in rng.choice(list(rows), len(rows))])
        out.append((cost(y[r], other[r]) - cost(y[r], plan[r])) / 12)
    return np.mean(out), *np.percentile(out, [2.5, 97.5])
for name in ("30 highest vibration", "30 longest since service"):
    mean, lo, hi = saving(over, plans[name])
    print(f"saving vs. {name}: ${mean:,.0f} a month (95% interval ${lo:,.0f} to ${hi:,.0f})")
# %%
q = truth[is_test]
print(f"perfect knowledge of the true risk: AUC {roc_auc_score(y, q):.3f}, "
      f"catches {y[q > P_STAR].sum()}, cost/month ${cost(y, q > P_STAR) / 12:,.0f}")
# %%
for col in ("pump_type", "supplier"):
    for g, r in test.groupby(col).indices.items():
        print(f"{col:9s} {g:12s} rows {len(r):4d}  AUC {roc_auc_score(y[r], p[r]):.2f}  "
              f"said {p[r].mean():.3f}  happened {y[r].mean():.3f}")
# %%
weak, _ = make_pumps(signal=1.2)                       # same utility, noisier failures
a, b = weak[weak.month <= "2024-11"], weak[weak.month >= "2025-01"]
pw = model.fit(a[F], a[target]).predict_proba(b[F])[:, 1]
yw = b[target].to_numpy()
simple = top_per_month(b.month, b.vibration_mm_s.fillna(0), 30)
print(f"weak signal: AUC {roc_auc_score(yw, pw):.3f}, model ${cost(yw, pw > P_STAR) / 12:,.0f}, "
      f"30 highest vibration ${cost(yw, simple) / 12:,.0f}, nobody ${cost(yw, yw < 0) / 12:,.0f}")
