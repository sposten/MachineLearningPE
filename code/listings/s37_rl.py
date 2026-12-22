# %%
import numpy as np
SLIP, GOAL, PIT, SHAPE = 0.1, (0, 3), (1, 3), (3, 4)      # 3 rows, 4 columns
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]; ARROW = "↑↓←→"
rng = np.random.default_rng(0)

def step(s, a):
    if rng.random() < SLIP:
        a = rng.integers(4)                               # the floor is slippery
    r, c = s[0] + MOVES[a][0], s[1] + MOVES[a][1]
    s2 = (r, c) if 0 <= r < 3 and 0 <= c < 4 else s       # walls: stay put
    if s2 == GOAL: return s2, 1.0, True
    if s2 == PIT:  return s2, -1.0, True
    return s2, -0.02, False                               # every step costs a little

Q = np.zeros(SHAPE + (4,))
for episode in range(5000):
    s, done = (2, 0), False
    while not done:
        a = rng.integers(4) if rng.random() < 0.1 else int(Q[s].argmax())      # explore a little
        s2, reward, done = step(s, a)
        target = reward + (0 if done else 0.95 * Q[s2].max())
        Q[s] += 0.1 * (target - Q[s])[a] * np.eye(4)[a]                         # nudge one entry
        s = s2
for r in range(3):
    row = [ARROW[Q[r, c].argmax()] for c in range(4)]
    print(*["G" if (r, c) == GOAL else "X" if (r, c) == PIT else row[c] for c in range(4)])
print("value of the start square:", Q[2, 0].max().round(2))
