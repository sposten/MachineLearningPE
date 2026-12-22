# %%
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

y    = np.array([1]*40 + [0]*960)                          # 40 real failures in 1,000
pred = np.array([1]*30 + [0]*10 + [1]*60 + [0]*900)        # 30 caught, 10 missed, 60 false alarms
tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
prec, rec = tp / (tp + fp), tp / (tp + fn)
print("TN FP FN TP:", tn, fp, fn, tp)
print(f"accuracy {(tp+tn)/1000:.3f}  precision {prec:.3f}  recall {rec:.3f}  "
      f"F1 {2*prec*rec/(prec+rec):.3f}  specificity {tn/(tn+fp):.4f}")
