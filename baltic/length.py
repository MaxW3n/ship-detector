"""Ship length from radar measurements, trained on the Lake Ontario ships (VH channel only)."""
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneGroupOut
ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data/baltic/length.joblib"
def features(o):
    return np.c_[np.log(o.extent_m), np.log(o.width_m), np.log(o.px), np.log(o.sum_vh), o.contrast_db, o.incidence, np.abs(np.cos(np.radians(o.angle)))]
def train():
    o = pd.read_parquet(ROOT/"outputs/training_table.parquet"); s = o[(o.label == "ship") & o.ais_length.notna()]
    X, y, g = features(s), s.ais_length.to_numpy(), s.mmsi.to_numpy(); p = np.zeros(len(s)); mk = lambda: RandomForestRegressor(300, min_samples_leaf=2, random_state=0, n_jobs=8)
    for tr, te in LeaveOneGroupOut().split(X, y, g): p[te] = np.exp(RandomForestRegressor(80, min_samples_leaf=2, random_state=0, n_jobs=8).fit(X[tr], np.log(y[tr])).predict(X[te]))
    print(f"median error {np.median(abs(p-y)):.0f} m, mean {np.mean(abs(p-y)):.0f} m on {len(s)} sightings, {len(set(g))} ships")
    joblib.dump(mk().fit(X, np.log(y)), FILE)
if __name__ == "__main__": train()
