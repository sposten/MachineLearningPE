# %%
from pumpdata import make_pumps
from pumplib import cost, top_per_month
import numpy as np

df, _ = make_pumps()
valid = df[(df.month >= "2024-07") & (df.month <= "2024-11")]
y = valid.fails_next_30d
rng = np.random.default_rng(0)
rules = {
    "visit nobody":               np.zeros(len(valid), bool),
    "20 at random":               top_per_month(valid.month, rng.random(len(valid))),
    "20 oldest":                  top_per_month(valid.month, valid.age_years),
    "20 longest since service":   top_per_month(valid.month, valid.months_since_service),
    "20 highest vibration":       top_per_month(valid.month, valid.vibration_mm_s.fillna(0)),
}
for name, visit in rules.items():
    print(f"{name:26s} caught {y[visit].sum():2d} of {y.sum()}   "
          f"cost per month ${cost(y, visit) / 5:,.0f}")
