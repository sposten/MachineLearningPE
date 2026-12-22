"""Synthetic monthly records for the fictional Cedar Hollow Water utility.

Every number is invented. Because we write the rules, we also know the true
probability of failure for every row, which real projects never get to see.
"""
import numpy as np
import pandas as pd

TYPES = ["booster", "centrifugal", "submersible"]
SUPPLIERS = ["Arden", "Brightwell", "Corvane"]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def make_pumps(n_pumps=240, start="2022-01", months=48, seed=7, signal=2.7):
    """Return (table, truth): one row per pump per month, and the true risk.

    signal sets how strongly hidden wear drives failures. Turn it down and even
    a perfect model has little to work with.
    """
    rng = np.random.default_rng(seed)
    dates = pd.period_range(start, periods=months, freq="M")
    kind = rng.choice(TYPES, n_pumps, p=[0.35, 0.40, 0.25])
    supplier = rng.choice(SUPPLIERS, n_pumps, p=[0.45, 0.35, 0.20])
    station = rng.integers(1, 13, n_pumps)
    age0 = rng.gamma(3.0, 3.5, n_pumps)              # age in years at the start
    frailty = rng.normal(0, 0.35, n_pumps)           # hidden: some pumps are lemons
    duty = rng.uniform(0.25, 0.95, n_pumps)          # share of the month spent running
    starts = rng.gamma(2.5, 2.0, n_pumps) + 1        # starts per day
    mount = rng.normal(0, 0.45, n_pumps)             # hidden: some mounts just shake more
    wear = rng.uniform(0, 1.2, n_pumps)              # hidden: true mechanical wear
    since = rng.integers(0, 15, n_pumps)             # months since last service

    rows, truth, hours_log = [], [], np.zeros((n_pumps, months + 1))
    for t, date in enumerate(dates):
        season = np.cos(2 * np.pi * (date.month - 7) / 12)      # peaks in July
        run_hours = np.clip(730 * duty * (1 + 0.15 * season)
                            + rng.normal(0, 25, n_pumps), 20, 730)
        age = age0 + t / 12
        wear = wear + 0.11 * run_hours / 400 * rng.lognormal(0, 0.35, n_pumps)
        vib = (1.6 + 1.2 * (kind == "centrifugal") + mount + 1.3 * wear
               + rng.normal(0, 0.55, n_pumps))
        temp = (52 + 5 * season + 4.0 * wear + 6 * duty
                + rng.normal(0, 3.0, n_pumps))
        flow = 1.0 - 0.055 * wear + rng.normal(0, 0.025, n_pumps)

        z = (-3.95 + signal * (wear - 1.4) + 0.045 * age
             + 0.10 * np.maximum(starts - 6, 0) * (age > 12)     # an interaction
             + 0.55 * (supplier == "Corvane") + frailty)
        p = sigmoid(z)
        fails = rng.random(n_pumps) < p               # fails within the NEXT 30 days

        v = np.where(rng.random(n_pumps) < np.where(kind == "submersible", 0.22, 0.03),
                     np.nan, vib)                     # hard-to-reach pumps lose readings
        rows.append(pd.DataFrame({
            "pump_id": [f"P{i:03d}" for i in range(n_pumps)],
            "month": date, "station": [f"S{s:02d}" for s in station],
            "pump_type": kind, "supplier": supplier,
            "age_years": age.round(1), "run_hours": run_hours.round(0),
            "starts_per_day": (starts + rng.normal(0, 0.4, n_pumps)).clip(0.5).round(1),
            "vibration_mm_s": v.round(2), "motor_temp_c": temp.round(1),
            "flow_ratio": flow.round(3), "months_since_service": since,
            "fails_next_30d": fails.astype(int)}))
        truth.append(p)

        routine = ~fails & (rng.random(n_pumps) < np.where(since >= 12, 0.30, 0.01))
        hours_log[:, t + 1] = (fails * rng.gamma(9, 2.0, n_pumps)        # emergency job
                               + routine * rng.gamma(6, 0.8, n_pumps)    # planned service
                               + rng.gamma(0.6, 0.8, n_pumps))           # odd jobs
        wear = np.where(fails, 0.10, np.where(routine, 0.25 * wear, wear))
        since = np.where(fails | routine, 0, since + 1)

    df = pd.concat(rows, ignore_index=True)
    # hours_log[:, t] holds technician hours worked DURING month t.
    H = hours_log[:, :months]
    quarter = np.array([(d.year, d.quarter) for d in dates])
    qtr, live, trail = np.zeros_like(H), np.zeros_like(H), np.zeros_like(H)
    for t in range(months):
        same = (quarter == quarter[t]).all(axis=1)
        qtr[:, t] = H[:, same].sum(axis=1)                       # includes LATER months
        live[:, t] = H[:, same & (np.arange(months) <= t)].sum(axis=1)     # so far this quarter
        trail[:, t] = H[:, max(0, t - 2):t + 1].sum(axis=1)      # only this month and before
    df["service_hours_qtr"] = qtr.T.ravel().round(1)
    df["service_hours_qtr_live"] = live.T.ravel().round(1)       # what the screen shows that day
    df["service_hours_trailing90"] = trail.T.ravel().round(1)
    return df, np.concatenate(truth)
