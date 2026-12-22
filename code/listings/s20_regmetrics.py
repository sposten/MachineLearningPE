# %%
import numpy as np
y    = np.array([10., 12., 15., 20., 40.])
pred = np.array([11., 11., 16., 18., 30.])
err = pred - y
print("MAE ", np.abs(err).mean())
print("RMSE", np.sqrt((err**2).mean()).round(3))
print("MAPE", f"{(np.abs(err) / y).mean():.1%}")
print("R2  ", (1 - (err**2).sum() / ((y - y.mean())**2).sum()).round(3))
print("bias", err.mean())
