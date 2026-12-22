# %%
from pumpdata import make_pumps
df, _ = make_pumps()                     # the second item is the hidden truth; hands off
hours = [c for c in df.columns if c.startswith("service_hours")]      # Section 27 looks at these
df = df.drop(columns=hours)
print(df.shape, "| pumps:", df.pump_id.nunique(),
      "| months:", df.month.min(), "to", df.month.max())
print(df.iloc[240 * 30 + 5].to_string())
# %%
print("failure rate:", round(df.fails_next_30d.mean(), 4),
      "| per month:", round(df.groupby("month").fails_next_30d.sum().mean(), 1))
print("missing vibration by type:")
print(df.vibration_mm_s.isna().groupby(df.pump_type).mean().round(3).to_string())
print("failure rate by supplier:")
print(df.groupby("supplier").fails_next_30d.agg(["mean", "size"]).round(3).to_string())
# %%
from pumplib import P_STAR
print("worth a visit when the chance of failure is above", round(P_STAR, 3))
# %%
train = df[df.month <= "2024-05"]        # labels for May are only known at the end of June
valid = df[(df.month >= "2024-07") & (df.month <= "2024-11")]
test  = df[df.month >= "2025-01"]
for name, d in [("train", train), ("valid", valid), ("test", test)]:
    print(f"{name}: {len(d):5d} rows, {d.fails_next_30d.sum():3d} failures")
