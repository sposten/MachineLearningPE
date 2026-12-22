# %%
from pumpdata import make_pumps
from pumplib import NUM, CAT, prep
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

df, _ = make_pumps()
history = df[df.month <= "2024-11"]
first = NUM[:-1] + ["service_hours_qtr"]           # everything the export gave us
A, B = train_test_split(history, test_size=0.25, random_state=0)
gb = make_pipeline(prep(first), HistGradientBoostingClassifier(
    learning_rate=0.05, max_iter=150, max_leaf_nodes=8, random_state=0))
gb.fit(A[first + CAT], A.fails_next_30d)
print("AUC:", round(roc_auc_score(B.fails_next_30d, gb.predict_proba(B[first + CAT])[:, 1]), 3))
# %%
imp = permutation_importance(gb, B[first + CAT], B.fails_next_30d, scoring="roc_auc",
                             n_repeats=5, random_state=0)
for name, v in sorted(zip(first + CAT, imp.importances_mean), key=lambda t: -t[1])[:5]:
    print(f"{name:22s} {v:.3f}")
# %%
pump = df[df.pump_id == df[(df.fails_next_30d == 1) & (df.month == "2023-04")].pump_id.iloc[0]]
print(pump[(pump.month >= "2023-03") & (pump.month <= "2023-07")][
    ["month", "fails_next_30d", "service_hours_qtr", "service_hours_trailing90"]].to_string(index=False))
# %%
pos = history.month.dt.month % 3                   # 1 = first month of a quarter, 0 = last
for p, label in [(1, "first month of quarter"), (2, "second month"), (0, "last month")]:
    m = pos == p
    print(f"{label:24s} AUC of service_hours_qtr alone: {roc_auc_score(history.fails_next_30d[m], history.service_hours_qtr[m]):.3f}")
# %%
fixed = NUM + CAT                                  # same model, trailing hours instead
gb2 = make_pipeline(prep(NUM), gb[-1]).fit(A[fixed], A.fails_next_30d)
print("without the leak, same random split:", round(roc_auc_score(B.fails_next_30d, gb2.predict_proba(B[fixed])[:, 1]), 3))
old, new = history[history.month <= "2024-05"], history[history.month >= "2024-07"]
for name, cols, num in [("leaky", first + CAT, first), ("clean", fixed, NUM)]:
    m = make_pipeline(prep(num), gb[-1]).fit(old[cols], old.fails_next_30d)
    print(f"{name}, tested on later months: {roc_auc_score(new.fails_next_30d, m.predict_proba(new[cols])[:, 1]):.3f}")
live = new.assign(service_hours_qtr=new.service_hours_qtr_live)     # what the crew's screen shows on scoring day
m = make_pipeline(prep(first), gb[-1]).fit(old[first + CAT], old.fails_next_30d)
q = m.predict_proba(live[first + CAT])[:, 1]
print(f"leaky, scored with live values: {roc_auc_score(new.fails_next_30d, q):.3f}, "
      f"average risk claimed {q.mean():.3f}, really happened {new.fails_next_30d.mean():.3f}")
print("failures it would have flagged (risk over 0.102):", int(new.fails_next_30d[q > 0.102].sum()), "of", int(new.fails_next_30d.sum()))
