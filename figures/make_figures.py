"""Rebuild every figure: python figures/make_figures.py
Needs numpy, scipy, pandas, scikit-learn, matplotlib and umap-learn.
Blue and orange are always paired with a second cue (label, marker, line style)."""
import pathlib, sys, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code" / "pumps"), str(ROOT / "code" / "listings")]
B, O, INK, G = "#2563eb", "#ea580c", "#0f172a", "#64748b"
plt.rcParams.update({"svg.fonttype": "none", "font.size": 11, "font.family": "sans-serif",
                     "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "axes.edgecolor": G,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "pe"})
SHADE = LinearSegmentedColormap.from_list("bo", ["#dbeafe", "#ffffff", "#ffedd5"])
warnings.filterwarnings("ignore")


def save(name):
    plt.tight_layout()
    plt.savefig(ROOT / "figures" / f"{name}.svg", metadata={"Date": None})
    plt.close()


def gd():
    x, y = np.array([1., 2, 3, 4, 5]), np.array([3.1, 4.9, 7.2, 8.8, 11.0])
    W, C = np.meshgrid(np.linspace(-0.4, 4.4, 200), np.linspace(-2.2, 4.2, 200))
    L = ((W[..., None] * x + C[..., None] - y) ** 2).mean(-1)
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.0), sharey=True)
    for a, lr, n, t in zip(ax, (0.002, 0.05, 0.0875), (60, 60, 7), ("too small: crawls", "about right", "too big: bounces out")):
        a.contour(W, C, L, levels=[.05, .3, 1, 3, 8, 18, 35], colors=G, linewidths=.7)
        w = b = 0.0; path = [(w, b)]
        for _ in range(n):
            e = w * x + b - y; w, b = w - lr * 2 * (e * x).mean(), b - lr * 2 * e.mean(); path.append((w, b))
        p = np.array(path); a.plot(p[:, 0], p[:, 1], "-o", color=O if lr > .06 else B, ms=3, lw=1.2)
        a.plot(1.97, 1.09, "*", color=INK, ms=11); a.set_xlim(-.4, 4.4); a.set_ylim(-2.2, 4.2)
        a.set_title(f"{t}\nrate {lr}", fontsize=10.5); a.set_xlabel("weight w")
    ax[0].set_ylabel("intercept b"); save("gradient-descent")


def overfit():
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    rng = np.random.default_rng(3); f = lambda v: np.sin(1.5 * np.pi * v)
    a, b = rng.uniform(0, 1, 20), rng.uniform(0, 1, 500)
    ya, yb = f(a) + rng.normal(0, .25, 20), f(b) + rng.normal(0, .25, 500)
    m = lambda d: make_pipeline(PolynomialFeatures(d, include_bias=False), StandardScaler(), LinearRegression()).fit(a[:, None], ya)
    g = np.linspace(a.min(), a.max(), 300)
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True)
    for q, d, t in zip(ax, (1, 3, 12), ("degree 1: underfit", "degree 3: about right", "degree 12: overfit")):
        q.plot(a, ya, "o", color=INK, ms=4); q.plot(g, f(g), "--", color=G, lw=1.3); q.plot(g, m(d).predict(g[:, None]), color=B if d == 3 else O, lw=2)
        q.set_ylim(-2, 2); q.set_title(t, fontsize=10.5); q.set_xlabel("x")
    ax[0].set_ylabel("y"); save("overfitting")
    D = range(1, 13); r = lambda M, x, y: np.sqrt(((M.predict(x[:, None]) - y) ** 2).mean())
    tr, te = [r(m(d), a, ya) for d in D], [r(m(d), b, yb) for d in D]
    fig, q = plt.subplots(figsize=(6.2, 3.1))
    q.plot(D, tr, "-o", color=B); q.plot(D, te, "--s", color=O); q.axhline(.25, color=G, ls=":")
    q.text(12.15, tr[-1], "training", color=B, va="center"); q.text(12.15, te[-1], "new data", color=O, va="center")
    q.text(8.2, .24, "noise floor", color=G, va="top"); q.set_xlim(.7, 14); q.set_ylim(0, 1.0)
    q.set_xlabel("polynomial degree (more flexible to the right)"); q.set_ylabel("RMSE"); q.set_xticks(list(D)); save("train-vs-test")


def trees():
    from sklearn.datasets import make_moons
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.tree import DecisionTreeClassifier
    X, y = make_moons(1000, noise=.3, random_state=0); A, _, a, _ = train_test_split(X, y, test_size=.5, random_state=0)
    gx, gy = np.meshgrid(np.linspace(-1.9, 2.9, 220), np.linspace(-1.5, 2, 220))
    fig, ax = plt.subplots(1, 2, figsize=(7, 3.2), sharey=True)
    for q, m, t in zip(ax, (DecisionTreeClassifier(random_state=0), RandomForestClassifier(300, min_samples_leaf=5, random_state=0)), ("one unlimited tree", "300 averaged trees")):
        Z = m.fit(A, a).predict_proba(np.c_[gx.ravel(), gy.ravel()])[:, 1].reshape(gx.shape)
        q.pcolormesh(gx, gy, Z, cmap=SHADE, vmin=0, vmax=1, rasterized=True); q.contour(gx, gy, Z, [.5], colors=INK, linewidths=1)
        q.plot(*A[a == 0][::2].T, "o", color=B, ms=3.2); q.plot(*A[a == 1][::2].T, "^", mfc="none", color=O, ms=4)
        q.set_title(t, fontsize=11); q.set_xlabel("feature 1")
    ax[0].set_ylabel("feature 2"); save("tree-vs-forest")


def curves():
    from sklearn.metrics import precision_recall_curve, roc_curve
    rng = np.random.default_rng(0); fig, ax = plt.subplots(1, 2, figsize=(7, 3.3))
    for rate, c, ls, at in ((.5, B, "-", .55), (.05, O, "--", .3), (.005, INK, ":", .12)):
        y = (rng.random(200_000) < rate).astype(int); s = rng.normal(1.5 * y, 1)
        f, t, _ = roc_curve(y, s); ax[0].plot(f[::200], t[::200], ls, color=c, lw=1.8)
        p, r, _ = precision_recall_curve(y, s); keep = r > .02; ax[1].plot(r[keep][::200], p[keep][::200], ls, color=c, lw=1.8)
        i = np.argmin(abs(r - .5)); ax[1].text(.52, p[i] + .04, f"{rate:.1%} positive", color=c, fontsize=10)
    ax[0].plot([0, 1], [0, 1], color=G, lw=.8); ax[0].text(.55, .42, "coin flip", color=G, fontsize=10)
    ax[0].text(.27, .62, "all three\noverlap", fontsize=10, color=INK)
    ax[0].set(xlabel="false positive rate", ylabel="recall (true positive rate)"); ax[0].set_title("ROC", fontsize=11)
    ax[1].set(xlabel="recall", ylabel="precision", ylim=(0, 1.05)); ax[1].set_title("Precision-recall", fontsize=11); save("roc-and-pr")


def calib():
    from sklearn.calibration import CalibratedClassifierCV, calibration_curve
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    from sklearn.naive_bayes import GaussianNB
    X, y = make_classification(20000, n_features=12, n_informative=3, n_redundant=7, weights=[.8], random_state=2)
    A, C, a, c = train_test_split(X, y, random_state=0); fig, q = plt.subplots(figsize=(4.6, 3.7))
    for m, col, st, t, pos in ((GaussianNB(), O, "--s", "naive Bayes, raw", (.42, .2)), (CalibratedClassifierCV(GaussianNB(), method="isotonic", cv=5), B, "-o", "after calibration", (.14, .8))):
        f, p = calibration_curve(c, m.fit(A, a).predict_proba(C)[:, 1], n_bins=10); q.plot(p, f, st, color=col, ms=5); q.text(*pos, t, color=col)
    q.plot([0, 1], [0, 1], ":", color=G); q.set(xlabel="what the model said", ylabel="how often it happened", xlim=(0, 1), ylim=(0, 1)); save("calibration")


def clusters():
    from sklearn.cluster import DBSCAN, KMeans
    from sklearn.datasets import make_moons
    M, _ = make_moons(400, noise=.06, random_state=0); fig, ax = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
    for q, l, t in zip(ax, (KMeans(2, n_init=10, random_state=0).fit_predict(M), DBSCAN(eps=.2).fit_predict(M)), ("k-means: cuts by distance", "DBSCAN: follows density")):
        q.plot(*M[l == 0].T, "o", color=B, ms=3.5); q.plot(*M[l == 1].T, "^", mfc="none", color=O, ms=4.5); q.set_title(t, fontsize=11); q.set_xlabel("x")
    ax[0].set_ylabel("y"); save("clusters")


def maps():
    import umap
    from sklearn.datasets import load_digits
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    X, y = load_digits(return_X_y=True); keep = np.random.default_rng(0).choice(len(X), 350, replace=False)
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 3.0))
    for q, m, t in zip(ax, (PCA(2), TSNE(random_state=0), umap.UMAP(random_state=0)), ("PCA", "t-SNE", "UMAP")):
        Z = m.fit_transform(X)
        for i in keep: q.text(*Z[i], str(y[i]), fontsize=7, ha="center", va="center", color=B if y[i] % 2 == 0 else O)
        q.set_xlim(Z[:, 0].min(), Z[:, 0].max()); q.set_ylim(Z[:, 1].min(), Z[:, 1].max()); q.set_xticks([]); q.set_yticks([]); q.set_title(t, fontsize=11)
    save("digit-maps")


def pumps():
    from pumpdata import make_pumps
    from pumplib import CAT, NUM, P_STAR, cost, prep, top_per_month
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    df, _ = make_pumps(); F = NUM + CAT
    fig, q = plt.subplots(figsize=(6.6, 3.0)); d = df[(df.month >= "2023-01") & (df.month <= "2023-12")]; f = d.fails_next_30d == 1
    k = np.arange(3); w = .36; pos = (d.month.dt.month - 1) % 3
    for off, col, c, h, lab in ((-w / 2, "service_hours_qtr", O, "//", "quarter total (leaks)"), (w / 2, "service_hours_trailing90", B, "", "last three months only")):
        v = [d[f & (pos == j)][col].mean() for j in k]
        q.bar(k + off, v, w, color="white" if h else c, edgecolor=c, hatch=h, label=lab)
        for j, z in zip(k, v): q.text(j + off, z + .5, f"{z:.1f}", ha="center", fontsize=10)
    q.set_xticks(k, ["1st month of quarter", "2nd month", "3rd month"]); q.set_ylabel("technician hours shown\nbefore a failure"); q.legend(frameon=False, fontsize=10); q.set_ylim(0, 26); save("leaky-column")
    a = df[df.month <= "2024-05"]; v = df[(df.month >= "2024-07") & (df.month <= "2024-11")]
    m = make_pipeline(prep(), LogisticRegression(alpha=10, max_iter=1000)).fit(a[F], a.fails_next_30d); p = m.predict_proba(v[F])[:, 1]; y = v.fails_next_30d
    K = np.arange(0, 121, 5); fig, q = plt.subplots(figsize=(6.4, 3.3))
    q.plot(K, [cost(y, top_per_month(v.month, p, k)) / 5e3 for k in K], "-", color=B, lw=2)
    q.plot(K, [cost(y, top_per_month(v.month, v.vibration_mm_s.fillna(0), k)) / 5e3 for k in K], "--", color=O, lw=2)
    o = p > P_STAR; q.plot(o.sum() / 5, cost(y, o) / 5e3, "*", color=INK, ms=14); q.annotate("model, risk above 0.102", (o.sum() / 5, cost(y, o) / 5e3), (48, 141), arrowprops={"arrowstyle": "-", "color": G}, fontsize=10)
    q.text(121, cost(y, top_per_month(v.month, p, 120)) / 5e3, "model's\ntop k", color=B, va="top", fontsize=10); q.text(121, cost(y, top_per_month(v.month, v.vibration_mm_s.fillna(0), 120)) / 5e3, "highest\nvibration", color=O, va="bottom", fontsize=10)
    q.set(xlabel="pumps visited per month", ylabel="cost per month (thousands of dollars)", xlim=(0, 140), ylim=(136, 214)); save("cost-curve")


def drift():
    from s31_monitor import live, fit_on, psi
    ms = sorted(live.month.unique()); fig, q = plt.subplots(figsize=(6.4, 3.0)); x = range(6)
    v = [psi(fit_on.vibration_mm_s.to_numpy(), live[live.month == m].vibration_mm_s.to_numpy()) for m in ms]
    t = [psi(fit_on[fit_on.month.dt.month == m.month].motor_temp_c.to_numpy(), live[live.month == m].motor_temp_c.to_numpy()) for m in ms]
    q.plot(x, v, "-o", color=O); q.plot(x, t, "--s", color=B); q.axhline(.25, color=G, ls=":")
    q.text(5.1, v[-1], "vibration", color=O, va="center"); q.text(5.1, t[-1], "motor temp", color=B, va="center"); q.text(0, .27, "look into it", color=G)
    q.axvline(2.5, color=INK, lw=.8); q.text(2.45, .52, "new sensors go in", ha="right", fontsize=10)
    q.set_xticks(x, [str(m) for m in ms]); q.set_ylabel("PSI"); q.set_xlim(-.2, 6); q.set_ylim(0, .6); save("drift")


if __name__ == "__main__":
    want = sys.argv[1:]
    for f in (gd, overfit, trees, curves, calib, clusters, maps, pumps, drift):
        if not want or f.__name__ in want:
            f(); print(f.__name__)
