"""Try to break the version 1.5 results: stronger baselines, held-out dates, feature removal, intervals."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from train_v15 import features
from lakeships.dataset import ROOT
o = pd.read_parquet(ROOT/"outputs/training_table.parquet")
s = o[(o.label == "ship") & o.ais_length.notna()].reset_index(drop=True)
X, y, g, day, ext = features(s), s.ais_length.to_numpy(), s.mmsi.to_numpy(), s.day.to_numpy(), s.extent_m.to_numpy()
rng = np.random.default_rng(0)
def forest(tr, te, cols=slice(None), seed=0):
    return np.exp(RandomForestRegressor(200, min_samples_leaf=2, random_state=seed, n_jobs=6).fit(X[tr][:, cols], np.log(y[tr])).predict(X[te][:, cols]))
M = {"extent - constant": lambda a, b: ext[b] - np.median(ext[a] - y[a]),
     "fitted line": lambda a, b: HuberRegressor(max_iter=1000).fit(ext[a, None]/100, y[a]).predict(ext[b, None]/100),
     "fitted curve": lambda a, b: IsotonicRegression(out_of_bounds="clip").fit(ext[a], y[a]).predict(ext[b]),
     "forest": forest, "forest, extent only": lambda a, b: forest(a, b, [0]), "forest, no extent": lambda a, b: forest(a, b, [1, 2, 3, 4, 5, 6, 7])}
def cv(name, folds):
    P = {k: np.zeros(len(s)) for k in M}
    for tr, te in folds:
        for k, f in M.items(): P[k][te] = f(tr, te)
    print(name)
    ships = np.unique(g); boot = [rng.integers(0, len(ships), len(ships)) for _ in range(2000)]
    for k, p in P.items():
        e = abs(p - y); d = abs(P["forest"] - y) - e; per = [d[g == q] for q in ships]
        ci = np.percentile([np.concatenate([per[i] for i in b]).mean() for b in boot], [2.5, 97.5])
        print(f"  {k:20s} median {np.median(e):4.0f}  mean {e.mean():4.0f}" + ("" if k == "forest" else f"   forest minus this {d.mean():+5.1f} (95% {ci[0]:+.1f} to {ci[1]:+.1f})"))
cv("ships held out (10 folds)", list(GroupKFold(10).split(X, y, g)))
both = [(np.nonzero((day != d) & ~np.isin(g, g[day == d]))[0], np.nonzero(day == d)[0]) for d in np.unique(day)]
cv("date and its ships held out", both)

b = o[o.label != "unknown"].reset_index(drop=True); yb = (b.label == "ship").astype(int).to_numpy(); Xb = features(b)
grp = np.where(b.mmsi.notna(), b.mmsi.fillna(0).astype("int64").astype(str), b.lon.round(2).astype(str) + "," + b.lat.round(2).astype(str))
ps = []
for seed in range(5):
    p = np.zeros(len(b))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(Xb, yb, grp):
        p[te] = RandomForestClassifier(200, min_samples_leaf=2, class_weight="balanced", random_state=seed, n_jobs=6).fit(Xb[tr], yb[tr]).predict_proba(Xb[te])[:, 1]
    ps.append(p)
p, u = np.mean(ps, 0), np.unique(grp); ix = {q: np.nonzero(grp == q)[0] for q in u}; diffs = []
for _ in range(1000):
    i = np.concatenate([ix[q] for q in rng.choice(u, len(u))]); diffs.append(average_precision_score(yb[i], p[i]) - average_precision_score(yb[i], b.peak_snr[i]))
print("ship or not: model", [round(average_precision_score(yb, q), 3) for q in ps], "brightness", round(average_precision_score(yb, b.peak_snr), 3), "| model minus brightness 95%", np.percentile(diffs, [2.5, 97.5]).round(3))
