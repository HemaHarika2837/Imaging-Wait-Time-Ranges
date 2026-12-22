"""DelayCount could not be rebuilt well for one facility. Does it use exams that had not started? Usage: 4b_delaycount_check.py <xlsx> <folder with F?.pkl>"""
import sys, json, joblib, numpy as np, pandas as pd, xgboost as xgb
out = {}
for f in ("F2", "F1", "F3"):
    d = pd.read_excel(sys.argv[1], sheet_name=f).dropna().sort_values("x_ArrivalDTTM", kind="stable").reset_index(drop=True); best = {}; tot = []; first = []
    alt = {f"started, wait>{t}": [] for t in (0, 1, 5, 10, 15)}; alt["any later exam included"] = []
    for _, g in d.groupby(d.x_ArrivalDTTM.dt.date):
        a, b, s, w = g.x_ArrivalDTTM.values, g.x_BeginDTTM.values, g.x_ScheduledDTTM.values, g.Wait.values
        for i in range(len(g)):
            p = b < a[i]
            for t in (0, 1, 5, 10, 15): alt[f"started, wait>{t}"].append((w[p] > t).sum())
            alt["any later exam included"].append((w > 0).sum()); first.append(p.sum())
    v = d.DelayCount.values; r = {k: [float((np.array(x) == v).mean()), float((np.abs(np.array(x) - v) <= 1).mean()), float((v - np.array(x)).mean())] for k, x in alt.items()}
    r["supplied exceeds exams started so far"] = float((v > np.array(first)).mean())
    D = joblib.load(f"{sys.argv[2]}/{f}.pkl"); P = json.load(open(f"results/{f}.json"))["params"]; n, y = D["n"], D["y"]; Z = np.column_stack([D["X"], D["safe"]]).astype("float32"); j = D["cols"].index("DelayCount")
    e = [np.abs(np.mean([xgb.XGBRegressor(**P, n_jobs=3, tree_method="hist", random_state=k).fit(M[:n], y[:n]).predict(M[n:]) for k in (1, 2, 3)], 0) - y[n:]).mean() for M in (Z, np.delete(Z, j, 1))]; r["test MAE with, without"] = [float(k) for k in e]; out[f] = r; print(f, r, flush=True)
json.dump(out, open("results/delaycount_check.json", "w"), indent=1)
