"""Models that give a new range to patients who are still waiting at a checkpoint (used by the app).
Fitted on the first 64% of exams and corrected on the next 16%. Usage: 7_build_update_models.py <folder with F1.pkl ... F4.pkl>"""
import sys, json, joblib, numpy as np, xgboost as xgb
for f in ("F1", "F2", "F3", "F4"):
    D = joblib.load(f"{sys.argv[1]}/{f}.pkl"); PQ = json.load(open(f"results/{f}.json"))["params_quantile"]; y, n, A, gap = D["y"], D["n"], D["A"], D["mts"] if f != "F4" else 0 * D["mts"]
    Z = np.column_stack([D["X"], D["safe"]]).astype("float32"); c = int(n * .8); I = np.arange(len(y)); out = {}
    for t in ((10, 20, 30) if f == "F4" else (0, 15, 30)):
        w = (y > t) & (gap + t >= 0); tr, ca = I[w & (I < c)], I[w & (I >= c) & (I < n)]
        m = xgb.XGBRegressor(**PQ, n_jobs=2, tree_method="hist", random_state=42, objective="reg:quantileerror", quantile_alpha=np.array([.1, .9])).fit(Z[tr], y[tr]); Q = np.maximum(np.sort(m.predict(Z[ca]), 1), t); s = np.sort(np.maximum(Q[:, 0] - y[ca], y[ca] - Q[:, 1]))
        out[t] = dict(model=m, add=float(s[min(len(s), int(np.ceil((len(s) + 1) * .8))) - 1]))
    joblib.dump(out, f"models/{f}_update.pkl", compress=3); print(f, {t: round(v["add"], 2) for t, v in out.items()}, flush=True)
