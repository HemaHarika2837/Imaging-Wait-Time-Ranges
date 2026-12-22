"""Combined-range models for the app: one for arrival and one for each checkpoint at which a patient is still waiting.
Fitted on the first 64% of exams and corrected on the next 16%. The app uses 50 trees in the forest to stay small (the paper uses 200).
Usage: 7_build_update_models.py <folder with F1.pkl ... F4.pkl>"""
import sys, json, joblib, numpy as np, xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
sys.path.insert(0, "app"); from ranges import pack_forest, limits
TREES = 50; rep = {}
def q90(s): s = np.sort(s); return float(s[min(len(s), int(np.ceil((len(s) + 1) * .9))) - 1])
def fit(Z, y, tr, ca, PQ, leaf, mf, floor=None):
    X = np.nan_to_num(Z[tr]); rf = RandomForestRegressor(TREES, min_samples_leaf=leaf, max_features=mf, n_jobs=2, random_state=42).fit(X, y[tr])
    m = dict(quant=xgb.XGBRegressor(**PQ, n_jobs=2, tree_method="hist", random_state=42, objective="reg:quantileerror", quantile_alpha=np.array([.1, .9])).fit(Z[tr], y[tr]), forest=pack_forest(rf, X, y[tr]), low=0., high=0.)
    lo, hi = limits(m, Z[ca], floor); m["low"], m["high"] = q90(lo - y[ca]), q90(y[ca] - hi); rf.n_jobs = 1; return m
for f in sys.argv[2:] or ("F1", "F2", "F3", "F4"):
    D = joblib.load(f"{sys.argv[1]}/{f}.pkl"); PQ = json.load(open(f"results/{f}.json"))["params_quantile"]; leaf, mf = json.load(open(f"results/extended/{f}_ranges.json"))["forest_settings"]
    y, n, gap = D["y"], D["n"], D["mts"] if f != "F4" else 0 * D["mts"]; Z = np.column_stack([D["X"], D["safe"]]).astype("float32"); c = int(n * .8); I = np.arange(len(y))
    out = dict(arrival=fit(Z, y, I[:c], I[c:n], PQ, leaf, mf), update={})
    for t in ((10, 20, 30) if f == "F4" else (0, 15, 30)):
        w = (y > t) & (gap + t >= 0); out["update"][t] = fit(Z, y, I[w & (I < c)], I[w & (I >= c) & (I < n)], PQ, leaf, mf, t)
    joblib.dump(out, f"models/{f}_combined.pkl", compress=5)
    lo, hi = limits(out["arrival"], Z[n:]); v = y[n:]; r = dict(trees=TREES, coverage=float(((v >= lo) & (v <= hi)).mean()), width=float((hi - lo).mean()), score=float(((hi - lo) + 10 * (np.maximum(lo - v, 0) + np.maximum(v - hi, 0))).mean()), update={})
    for t, m in out["update"].items():
        k = I[(y > t) & (gap + t >= 0) & (I >= n)]; a, b = limits(m, Z[k], t); r["update"][str(t)] = dict(n=len(k), coverage=float(((y[k] >= a) & (y[k] <= b)).mean()))
    json.dump(r, open(f"results/extended/{f}_app.json", "w"), indent=1); print(f, r, flush=True)
