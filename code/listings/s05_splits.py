# %%
import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split

rng = np.random.default_rng(0)
person = np.repeat(np.arange(8), 5)           # 8 people, 5 recordings each
idx = np.arange(40)

tr, te = train_test_split(idx, test_size=0.25, random_state=0)
print("random split: people on both sides:",
      sorted(set(person[tr].tolist()) & set(person[te].tolist())))

tr, te = next(GroupShuffleSplit(test_size=0.25, random_state=0)
              .split(idx, groups=person))
print("group split:  people on both sides:",
      sorted(set(person[tr].tolist()) & set(person[te].tolist())))
