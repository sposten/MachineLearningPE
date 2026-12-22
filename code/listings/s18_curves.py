# %%
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

y     = np.array([1,    0,    1,    0,    0,    1,    0,    0])
score = np.array([0.90, 0.80, 0.70, 0.55, 0.40, 0.35, 0.20, 0.10])
pairs = [(p > n) + 0.5 * (p == n) for p in score[y == 1] for n in score[y == 0]]
print("AUC by counting pairs:", round(np.mean(pairs), 3),
      " sklearn:", round(roc_auc_score(y, score), 3))
print("average precision:", round(average_precision_score(y, score), 3))
# %%
rng = np.random.default_rng(0)
for rate in (0.5, 0.05, 0.005):
    y = (rng.random(200_000) < rate).astype(int)
    s = rng.normal(1.5 * y, 1)                             # same separation every time
    print(f"positives {rate:5.1%}: ROC AUC {roc_auc_score(y, s):.3f}   "
          f"average precision {average_precision_score(y, s):.3f}")
# %%
def best_threshold(false_alarm_cost, miss_cost):
    """Flag when p * miss_cost > (1 - p) * false_alarm_cost."""
    return false_alarm_cost / (false_alarm_cost + miss_cost)
print(best_threshold(1, 1), round(best_threshold(100, 1900), 3))
