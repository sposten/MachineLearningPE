"""Shared pieces of the Cedar Hollow Water project (Part 4)."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

VISIT, PLANNED, EMERGENCY = 900, 3000, 14000        # dollars
WORKS = 0.8                                         # share of failures a visit prevents
CREW = 20                                           # pumps the crew can visit per month
NUM = ["age_years", "run_hours", "starts_per_day", "vibration_mm_s", "motor_temp_c",
       "flow_ratio", "months_since_service", "service_hours_trailing90"]
CAT = ["pump_type", "supplier"]
P_STAR = VISIT / (WORKS * (EMERGENCY - PLANNED))


def cost(y, visit):
    """Dollars spent on these pump-months, on average, if we visit where visit is True."""
    y, visit = np.asarray(y, bool), np.asarray(visit, bool)
    visited_fail = WORKS * PLANNED + (1 - WORKS) * EMERGENCY
    return visit.sum() * VISIT + (y & visit).sum() * visited_fail + (y & ~visit).sum() * EMERGENCY


def top_per_month(months, score, k=20):
    """True for the k highest scores within each month."""
    months, score = np.asarray(months.astype(str)), np.asarray(score)
    pick = np.zeros(len(score), bool)
    for m in np.unique(months):
        rows = np.flatnonzero(months == m)
        pick[rows[np.argsort(-score[rows], kind="stable")[:k]]] = True
    return pick


def prep(num=NUM, cat=CAT):
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
