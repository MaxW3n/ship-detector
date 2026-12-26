"""Version 1.5 models, trained on the tuning and extra scenes, never the test scenes.

A. length: how long is the ship, from its radar measurements
B. ship or not: only runs once there are enough "not ship" examples
Every score is from ships the model never saw: all sightings of one ship stay in the same fold.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, joblib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import RidgeCV
from sklearn.metrics import average_precision_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from lakeships.dataset import build, ROOT

def features(o):
    return np.c_[np.log(o.extent_m), np.log(o.width_m), np.log(o.px), np.log(o.sum_vh), o.contrast_db, o.vv_vh_db, o.incidence,
                 np.abs(np.cos(np.radians(o.angle)))]

def main():
    o = build(); print(o.label.value_counts().to_string()); print()
    o.to_parquet(ROOT/"outputs/training_table.parquet")
    s = o[(o.label == "ship") & o.ais_length.notna()].reset_index(drop=True)
    X, y, g = features(s), s.ais_length.to_numpy(), s.mmsi.to_numpy()
    print(f"A. LENGTH: {len(s)} sightings of {len(set(g))} ships, {y.min():.0f} to {y.max():.0f} m")
    models = {"ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 3, 20))),
              "forest": lambda: RandomForestRegressor(400, min_samples_leaf=2, random_state=0, n_jobs=4)}
    pred = {k: np.zeros(len(s)) for k in ["always guess median", "extent - constant", *models]}
    ext = s.extent_m.to_numpy()
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        pred["always guess median"][te] = np.median(y[tr])
        pred["extent - constant"][te] = ext[te] - np.median(ext[tr] - y[tr])
        for k, mk in models.items(): pred[k][te] = np.exp(mk().fit(X[tr], np.log(y[tr])).predict(X[te]))
    for k, p in pred.items(): print(f"  {k:22s} median error {np.median(abs(p-y)):5.0f} m   mean error {np.mean(abs(p-y)):5.0f} m")
    for lo, hi in ((0, 50), (50, 150), (150, 999)):
        m = (y >= lo) & (y < hi)
        if m.any(): print(f"  {lo}-{hi} m, n={m.sum()}: " + ", ".join(f"{k} {np.median(abs(p-y)[m]):.0f}" for k, p in pred.items()))
    rng, ships = np.random.default_rng(0), np.unique(g)
    base = abs(pred["extent - constant"] - y)
    for k in models:   # does the model beat the simple rule? resample whole ships
        diff = abs(pred[k] - y) - base; per = [diff[g == q] for q in ships]
        bs = [np.concatenate([per[i] for i in rng.integers(0, len(ships), len(ships))]).mean() for _ in range(4000)]
        print(f"  {k} minus simple rule: {diff.mean():+.1f} m mean error (95% {np.percentile(bs, 2.5):+.1f} to {np.percentile(bs, 97.5):+.1f}; below 0 = better)")
    pd.DataFrame({"id": s.id, "true": y, **pred}).to_csv(ROOT/"outputs/length_predictions.csv", index=False)
    joblib.dump({k: mk().fit(X, np.log(y)) for k, mk in models.items()}, ROOT/"outputs/length_model.joblib")

    b = o[o.label != "unknown"].reset_index(drop=True); neg = b[b.label == "not_ship"]
    # sightings of one fixed object share a group, so it can't be in training and testing
    grp = np.where(b.mmsi.notna(), b.mmsi.fillna(0).astype("int64").astype(str), b.lon.round(2).astype(str) + "," + b.lat.round(2).astype(str))
    ng = len(set(grp[b.label == "not_ship"]))
    print(f"\nB. SHIP OR NOT: {len(b)-len(neg)} ship, {len(neg)} not ship from {ng} places, {(o.label=='unknown').sum()} unknown")
    if ng < 10: print("  Not trained: needs 'not ship' examples from at least 10 places. Hand labels come next."); return
    yb = (b.label == "ship").astype(int).to_numpy(); Xb = features(b); p = np.zeros(len(b))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(Xb, yb, grp):
        p[te] = RandomForestClassifier(400, min_samples_leaf=2, class_weight="balanced", random_state=0, n_jobs=4).fit(Xb[tr], yb[tr]).predict_proba(Xb[te])[:, 1]
    print(f"  average precision: model {average_precision_score(yb, p):.2f}, brightness alone {average_precision_score(yb, b.peak_snr):.2f}, chance {yb.mean():.2f}")
if __name__ == "__main__": main()
