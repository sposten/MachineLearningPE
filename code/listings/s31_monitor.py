# %%
import numpy as np
from pumpdata import make_pumps
from pumplib import NUM, CAT, prep
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

def psi(ref, new, bins=10):
    """Population stability index: 0 = same shape; bigger = more drift."""
    ref, new = ref[~np.isnan(ref)], new[~np.isnan(new)]
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1])
    share = lambda v: np.bincount(np.searchsorted(edges, v), minlength=bins) / len(v) + 1e-4
    a, b = share(ref), share(new)
    return ((b - a) * np.log(b / a)).sum()

df, _ = make_pumps(months=54)                          # six extra months: 2026-01 to 2026-06
F, target = NUM + CAT, "fails_next_30d"
fit_on = df[df.month <= "2025-11"]
model = make_pipeline(prep(), LogisticRegression(alpha=10, max_iter=1000))
model.fit(fit_on[F], fit_on[target])

live = df[df.month >= "2026-01"].copy()
swapped = live.station.isin(["S02", "S05", "S07", "S11"]) & (live.month >= "2026-04")
live.loc[swapped, "vibration_mm_s"] /= 25.4            # new sensors report inches per second
# %%
for month, d in live.groupby("month"):
    same = fit_on[fit_on.month.dt.month == month.month]          # the same month in earlier years
    drift = lambda col, ref: psi(ref[col].to_numpy(), d[col].to_numpy())
    print(f"{month}  vibration {drift('vibration_mm_s', fit_on):.2f}  "
          f"motor temp {drift('motor_temp_c', fit_on):.2f}"
          f"  (vs. same month: {drift('motor_temp_c', same):.2f})  "
          f"mean prediction {model.predict_proba(d[F])[:, 1].mean():.3f}")
# %%
q = live[live.month >= "2026-04"]
auc = lambda rows: roc_auc_score(rows[target], model.predict_proba(rows[F])[:, 1])
fixed = q.copy()
fixed.loc[swapped[q.index], "vibration_mm_s"] *= 25.4
print(f"AUC April-June, wrong units: {auc(q):.3f}   units fixed: {auc(fixed):.3f}")
def check(d):
    bad = d.vibration_mm_s.dropna()
    bad = bad[(bad < 0.3) | (bad > 25)]
    return f"{len(bad)} readings outside 0.3-25 mm/s" if len(bad) else "ok"
print("March:", check(live[live.month == "2026-03"]),
      "| April:", check(live[live.month == "2026-04"]))
