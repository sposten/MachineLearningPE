# %%
import numpy as np
rng = np.random.default_rng(0)
n = 100_000
group = rng.integers(0, 2, n)                              # two groups, A = 0 and B = 1
p = np.where(group == 0, rng.beta(2, 6, n), rng.beta(3, 4, n))        # different base rates
y = rng.random(n) < p                                      # so p is perfectly calibrated
flag = p > 0.5
for g, name in enumerate("AB"):
    m = group == g
    print(f"group {name}: base rate {y[m].mean():.2f}  flagged {flag[m].mean():.2f}  "
          f"precision {y[m & flag].mean():.2f}  "
          f"false positive rate {flag[m & ~y].mean():.2f}  recall {flag[m & y].mean():.2f}")
