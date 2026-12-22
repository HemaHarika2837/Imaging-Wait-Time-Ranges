"""Supporting analyses for one facility: data audit, leakage test, input ablations, stability over time, SHAP, transfer.
Usage: 4_supporting_analyses.py F1 <folder with F1.pkl ... F4.pkl> <WaitData_Published.xlsx>"""
import sys, json, joblib, numpy as np, pandas as pd, xgboost as xgb
f, src, xlsx = sys.argv[1:4]; D = joblib.load(f"{src}/{f}.pkl"); R = json.load(open(f"results/{f}.json")); S = {}
y, n, mts = D["y"], D["n"], D["mts"]; N = len(y); c = int(n * .8); yt = y[n:]; rng = np.random.default_rng(7)
K = dict(n_jobs=2, tree_method="hist"); P, PQ = R["params"], R["params_quantile"]; AL = np.array([.1, .9]); QX = dict(objective="reg:quantileerror", quantile_alpha=AL)
cols = D["cols"] + ["Prev_Wait", "Prev2_Wait", "Prev3_Wait", "Rolling5_Wait", "Rolling10_Wait", "Rolling5_Std", "Rolling10_Std"]
Z = np.column_stack([D["X"], D["safe"]]).astype("float32"); q = lambda s: np.sort(s)[min(len(s), int(np.ceil((len(s) + 1) * .8))) - 1]
nt = N - n; nb = int(np.ceil(nt / 50)); BS = [(rng.integers(0, nt - 50, nb)[:, None] + np.arange(50)).ravel()[:nt] for _ in range(2000)]
ci = lambda v: [float(v.mean())] + [float(k) for k in np.quantile([v[i].mean() for i in BS], [.025, .975])]
# ---- 1 data description and audit of supplied fields
d = pd.read_excel(xlsx, sheet_name=f).dropna().sort_values("x_ArrivalDTTM", kind="stable").reset_index(drop=True); A, B, w = d.x_ArrivalDTTM.values, d.x_BeginDTTM.values, d.Wait.values
days = d.x_ArrivalDTTM.dt.date; S["data"] = dict(n=len(d), raw_fields=d.shape[1], inputs=len(cols), days=int(days.nunique()), per_day=len(d) / days.nunique(), mean=float(w.mean()), sd=float(w.std(ddof=1)), median=float(np.median(w)), p5=float(np.quantile(w, .05)), p95=float(np.quantile(w, .95)), early=float((w < 0).mean()), early_train=float((y[:n] < 0).mean()), early_test=float((yt < 0).mean()), late15=float((w > 15).mean()), prev_unknown=float((B[:-1] >= A[1:]).mean()), first=str(d.x_ArrivalDTTM.min())[:10], last=str(d.x_ArrivalDTTM.max())[:10])
rec = {k: [] for k in ("AvgDelayForDay", "DelayCount", "FlowCount2", "LineCount0")}
for _, g in d.groupby(days):
    a, b, v = g.x_ArrivalDTTM.values, g.x_BeginDTTM.values, g.Wait.values
    for i in range(len(g)):
        p = b < a[i]; rec["AvgDelayForDay"].append(v[p].mean() if p.any() else 0.); rec["DelayCount"].append((v[p] > 0).sum()); rec["FlowCount2"].append((p & (b >= a[i] - np.timedelta64(30, "m"))).sum()); rec["LineCount0"].append(((a < a[i]) & (b >= a[i])).sum())
S["audit"] = {k: [float((np.abs(np.array(v) - d[k].values) < .01).mean()), float((np.abs(np.array(v) - d[k].values) <= 1).mean())] for k, v in rec.items() if k in d}
unv = [k for k in ["mintime", "maxtime", "Median5"] + [f"MostRecent{i}" for i in range(1, 6)] if k in d]; S["unverified"] = dict(fields=unv, max_r=float(d[unv].corrwith(d.Wait).abs().max()) if unv else None)
clock = d.x_ArrivalDTTM.dt.hour + d.x_ArrivalDTTM.dt.minute / 60
if "StartTime" in d: S["clock_shift"] = [float((d.StartTime - clock).min()), float((d.StartTime - clock).max())]
print(f, "audit", S["audit"], flush=True)
# ---- 2 leakage and input ablations (three seeds averaged)
def err(M):
    return np.abs(np.mean([xgb.XGBRegressor(**P, **K, random_state=s).fit(M[:n], y[:n]).predict(M[n:]) for s in (1, 2, 3)], 0) - yt)
X, sf, lk = D["X"], D["safe"].astype("float32"), D["naive"].astype("float32"); E = dict(all_safe=err(Z), all_leaky=err(np.column_stack([X, lk])), no_lags=err(X), lags_safe=err(sf), lags_leaky=err(lk), no_unverified=err(np.delete(Z, [cols.index(k) for k in unv], 1)))
if f != "F4": E["no_schedule_gap"] = err(np.delete(Z, cols.index("Minutes_To_Scheduled"), 1))
S["mae"] = {k: float(v.mean()) for k, v in E.items()}; S["diff"] = {"safe_minus_leaky": ci(E["all_safe"] - E["all_leaky"]), "lags_safe_minus_leaky": ci(E["lags_safe"] - E["lags_leaky"]), "no_lags_minus_safe": ci(E["no_lags"] - E["all_safe"]), "no_unverified_minus_all": ci(E["no_unverified"] - E["all_safe"])}
if f != "F4": S["diff"]["no_gap_minus_all"] = ci(E["no_schedule_gap"] - E["all_safe"])
print(f, "ablation", S["mae"], flush=True)
# ---- 3 test predictions, outcome groups, SHAP
def ranges(tr, te):
    k = int(tr * .8); m = xgb.XGBRegressor(**P, **K, random_state=42).fit(Z[:k], y[:k]); pc, pt = m.predict(Z[k:tr]), m.predict(Z[tr:te]); r = q(np.abs(y[k:tr] - pc))
    Q = xgb.XGBRegressor(**PQ, **K, **QX, random_state=42).fit(Z[:k], y[:k]); a, b = np.sort(Q.predict(Z[k:tr]), 1), np.sort(Q.predict(Z[tr:te]), 1); e = q(np.maximum(a[:, 0] - y[k:tr], y[k:tr] - a[:, 1]))
    return pt - r, pt + r, b[:, 0] - e, b[:, 1] + e
full = xgb.XGBRegressor(**P, **K, random_state=42).fit(Z[:n], y[:n]); point = full.predict(Z[n:]); lo1, hi1, lo2, hi2 = ranges(n, N)
np.savez_compressed(f"results/{f}_test_predictions.npz", y=yt, point=point, lo_same=lo1, hi_same=hi1, lo_own=lo2, hi_own=hi2, gap=mts[n:])
ae = np.abs(point - yt); S["point"] = dict(mae=ci(ae), guess=ci(np.abs(y[:n].mean() - yt)), r2=float(1 - ((yt - point) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()), rmse=float(np.sqrt(((yt - point) ** 2).mean())), within15=float((ae <= 15).mean()))
G = {"early (< 0)": yt < 0, "0 to 15": (yt >= 0) & (yt <= 15), "15 to 30": (yt > 15) & (yt <= 30), "> 30": yt > 30}
S["by_outcome"] = {k: dict(n=int(g.sum()), mae=float(ae[g].mean()), bias=float((point - yt)[g].mean()), same=float(((yt >= lo1) & (yt <= hi1))[g].mean()), own=float(((yt >= lo2) & (yt <= hi2))[g].mean())) for k, g in G.items() if g.sum() >= 30}
W = hi2 - lo2; S["width_own"] = [float(v) for v in np.quantile(W, [.1, .5, .9])]; S["width_same"] = float((hi1 - lo1).mean())
sh = np.abs(full.get_booster().predict(xgb.DMatrix(Z[n:]), pred_contribs=True)[:, :-1]).mean(0); o = np.argsort(-sh)[:12]; S["shap"] = [[cols[i], float(sh[i]), float(sh[i] / sh.sum())] for i in o]
# ---- 4 stability: expanding window over five later periods
S["walk"] = []; cut = [int(N * k) for k in (.5, .6, .7, .8, .9, 1)]
for a, b in zip(cut, cut[1:]):
    p = xgb.XGBRegressor(**P, **K, random_state=42).fit(Z[:a], y[:a]).predict(Z[a:b]); L = ranges(a, b); v = y[a:b]; S["walk"].append(dict(train=a, test=b - a, mae=float(np.abs(p - v).mean()), guess=float(np.abs(y[:a].mean() - v).mean()), same=float(((v >= L[0]) & (v <= L[1])).mean()), own=float(((v >= L[2]) & (v <= L[3])).mean())))
# ---- 5 transfer between the three scheduled facilities, five starting points for the local sample
if f != "F4":
    O = {g: joblib.load(f"{src}/{g}.pkl") for g in ("F1", "F2", "F3") if g != f}; assert all(v["cols"] == D["cols"] for v in O.values())
    SX = np.vstack([np.column_stack([v["X"], v["safe"]])[:v["n"]] for v in O.values()]).astype("float32"); SY = np.concatenate([v["y"][:v["n"]] for v in O.values()]); fit = lambda a, b, **k: np.abs(xgb.XGBRegressor(**P, **K, random_state=42).fit(a, b, **k).predict(Z[n:]) - yt)
    S["transfer"] = dict(others_only=float(fit(SX, SY).mean()), curve=[])
    for k in (250, 500, 1000, 2000, 5000):
        lo, mi = [], []
        for s in np.linspace(0, n - k, 5).astype(int):
            i = slice(s, s + k); lo.append(fit(Z[i], y[i]).mean()); mi.append(fit(np.vstack([SX, Z[i]]), np.r_[SY, y[i]], sample_weight=np.r_[np.full(len(SY), .5 * k / len(SY) + 1e-3), np.ones(k)]).mean())
        S["transfer"]["curve"].append(dict(k=k, local=[float(np.mean(lo)), float(np.min(lo)), float(np.max(lo))], pooled=[float(np.mean(mi)), float(np.min(mi)), float(np.max(mi))], pooled_wins=int(np.sum(np.array(mi) < np.array(lo)))))
json.dump(S, open(f"results/{f}_supporting.json", "w"), indent=1); print(f, "done", flush=True)
