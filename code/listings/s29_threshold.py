# %%
import numpy as np
from pumpdata import make_pumps
from pumplib import NUM, CAT, P_STAR, prep, cost, top_per_month
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

df, _ = make_pumps()
F, target = NUM + CAT, "fails_next_30d"
train = df[df.month <= "2024-05"]
valid = df[(df.month >= "2024-07") & (df.month <= "2024-11")]
model = make_pipeline(prep(), LogisticRegression(alpha=10, max_iter=1000))
model.fit(train[F], train[target])
p, y = model.predict_proba(valid[F])[:, 1], valid[target].to_numpy()

order = np.argsort(p)
for group in np.array_split(order, 5):
    print(f"model said {p[group].mean():.3f}   really happened {y[group].mean():.3f}")
# %%
for k in (0, 10, 20, 40, 80, 240):
    visit = top_per_month(valid.month, p, k)
    print(f"visit {k:3d} a month: caught {y[visit].sum():2d}, "
          f"cost per month ${cost(y, visit) / 5:,.0f}")
over = p > P_STAR
print(f"visit everything above {P_STAR:.3f}: {over.sum() / 5:.0f} a month, "
      f"caught {y[over].sum()}, cost per month ${cost(y, over) / 5:,.0f}")
