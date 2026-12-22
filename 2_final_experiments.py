"""Final experiments for one facility sheet (F1-F4). All tuning uses only the first 64% of exams,
calibration the next 16%, and the last 20% is the test set. Usage: 2_final_experiments.py F1 <folder with F1.pkl>"""
import sys, json, time, joblib, numpy as np, xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
f, src = sys.argv[1], sys.argv[2]; t0 = time.time()
D = joblib.load(f"{src}/{f}.pkl"); y, n, A, mts = D["y"], D["n"], D["A"], D["mts"]
Z = np.column_stack([D["X"], D["safe"]]).astype("float32"); N = len(y); c = int(n * .8); yt = y[n:]
B = A + y + (0 if f == "F4" else mts) + 1            # start time, +1 min for rounding, so never too early
rng = np.random.default_rng(42); K = dict(n_jobs=2, random_state=42, tree_method="hist"); AL = np.array([.1, .9])
def draw(): return dict(n_estimators=int(rng.choice([200, 300, 500, 700])), max_depth=int(rng.integers(3, 9)), learning_rate=float(rng.choice([.02, .03, .05, .08])), subsample=float(rng.choice([.7, .8, 1.])), colsample_bytree=float(rng.choice([.4, .6, .8, 1.])), min_child_weight=int(rng.choice([1, 5, 20, 50])))
def pin(p, t): return np.mean([np.maximum(a * (t - p[:, i]), (a - 1) * (t - p[:, i])).mean() for i, a in enumerate(AL)])
folds = list(TimeSeriesSplit(5).split(Z[:c]))
def tune(m, k, extra, loss):
    best = (1e9, None)
    for _ in range(k):
        g = draw(); e = np.mean([loss(m(**g, **K, **extra).fit(Z[a], y[a]).predict(Z[b]), y[b]) for a, b in folds])
        if e < best[0]: best = (e, g)
    return best
mae = lambda p, t: float(np.abs(p - t).mean())
cvP, P = tune(xgb.XGBRegressor, 40, {}, mae); QX = dict(objective="reg:quantileerror", quantile_alpha=AL); cvQ, PQ = tune(xgb.XGBRegressor, 15, QX, pin)
print(f, "tuned", round(time.time() - t0), "s", flush=True)
R = dict(facility=f, n_train=n, n_cal=n - c, n_test=N - n, params=P, params_quantile=PQ)
full = xgb.XGBRegressor(**P, **K).fit(Z[:n], y[:n]); point = full.predict(Z[n:])
rf = RandomForestRegressor(200, min_samples_leaf=10, max_features=1/3, n_jobs=2, random_state=42)
Zi = np.nan_to_num(Z)
R["mae"] = dict(guess_average=mae(y[:n].mean(), yt), ridge=mae(make_pipeline(StandardScaler(), Ridge(10.)).fit(Zi[:n], y[:n]).predict(Zi[n:]), yt),
    random_forest=mae(rf.fit(Zi[:n], y[:n]).predict(Zi[n:]), yt), catboost=mae(CatBoostRegressor(iterations=500, depth=6, learning_rate=.05, random_seed=42, verbose=0, thread_count=2, allow_writing_files=False).fit(Z[:n], y[:n]).predict(Z[n:]), yt), xgboost=mae(point, yt))
if f == "F4": R["mae"]["arrival_to_start"] = R["mae"]["xgboost"]
else: tot = y + mts; R["mae"].update(arrival_to_start_guess=mae(tot[:n].mean(), tot[n:]), arrival_to_start=mae(point + mts[n:], tot[n:]))
# ---- ranges: every model below is fitted on rows before c only
base = xgb.XGBRegressor(**P, **K).fit(Z[:c], y[:c]); pb = base.predict(Z[c:])
qx = xgb.XGBRegressor(**PQ, **K, **QX).fit(Z[:c], y[:c]); qb = np.sort(qx.predict(Z[c:]), 1)
rf.fit(Zi[:c], y[:c]); L = rf.apply(Zi[:c]); T = rf.apply(Zi[c:]); maps = []
for j in range(L.shape[1]):
    o = np.argsort(L[:, j], kind="stable"); u, s = np.unique(L[o, j], return_index=True); maps.append(dict(zip(u, np.split(y[:c][o], s[1:]))))
qf = np.empty((N - c, 2))                               # quantile regression forest, as used for emergency waits by Arora et al.
for i in range(N - c):
    v = [maps[j][T[i, j]] for j in range(L.shape[1])]; w = np.concatenate([np.full(len(k), 1 / len(k)) for k in v]); v = np.concatenate(v); o = np.argsort(v); cw = np.cumsum(w[o]) / w.sum(); qf[i] = v[o][np.searchsorted(cw, AL)]
q = lambda s: float(np.sort(s)[min(len(s), int(np.ceil((len(s) + 1) * .8))) - 1]); yc = y[c:]; m = n - c
sf = np.abs(yc - pb); cq = lambda b: np.maximum(b[:, 0] - yc, yc - b[:, 1]); sx, sq = cq(qb), cq(qf)
def rolling(s, W=1500):                                # width from the latest W exams that had already started
    o = np.argsort(B[c:], kind="stable"); so = s[o]; pos = np.searchsorted(B[c:][o], A[n:], side="left"); return np.array([q(so[max(0, k - W):k]) for k in pos])
rx = rolling(sx); I = {"Same range for all": (pb[m:] - q(sf[:m]), pb[m:] + q(sf[:m])), "Quantile forest": (qf[m:, 0], qf[m:, 1]), "Quantile forest + conformal": (qf[m:, 0] - q(sq[:m]), qf[m:, 1] + q(sq[:m])),
    "XGBoost quantiles": (qb[m:, 0], qb[m:, 1]), "XGBoost quantiles + conformal": (qb[m:, 0] - q(sx[:m]), qb[m:, 1] + q(sx[:m])), "XGBoost quantiles + rolling conformal": (qb[m:, 0] - rx, qb[m:, 1] + rx)}
nt = N - n; nb = int(np.ceil(nt / 50)); BS = [(rng.integers(0, nt - 50, nb)[:, None] + np.arange(50)).ravel()[:nt] for _ in range(1000)]
ci = lambda v: [float(v.mean())] + [float(k) for k in np.quantile([v[i].mean() for i in BS], [.025, .975])]
groups = {"predicted wait": np.digitize(point, np.quantile(point, [.2, .4, .6, .8]))}
if f != "F4": groups["schedule gap"] = np.digitize(mts[n:], np.quantile(mts[n:], [.2, .4, .6, .8]))
R["ranges"] = {}; IS = {}
for k, (lo, hi) in I.items():
    ok = ((yt >= lo) & (yt <= hi)).astype(float); IS[k] = (hi - lo) + 10 * np.maximum(lo - yt, 0) + 10 * np.maximum(yt - hi, 0)
    R["ranges"][k] = dict(coverage=ci(ok), width=float((hi - lo).mean()), interval_score=ci(IS[k]), by_fifth={g: [float(ok[z == h].mean()) for h in range(5)] for g, z in groups.items()})
R["score_gain_vs_same_range"] = {k: ci(IS["Same range for all"] - IS[k]) for k in I}; R["score_gain_vs_quantile_forest"] = {k: ci(IS["Quantile forest"] - IS[k]) for k in I}
# ---- alerts: threshold chosen on the calibration rows to catch about 70% of late patients
R["alerts"] = {}; clf = {}
for thr in (15, 30):
    z = (y > thr).astype(int); g = xgb.XGBClassifier(**{**P, "n_estimators": 300, "max_depth": 4, "learning_rate": .05}, **K).fit(Z[:c], z[:c]); p = g.predict_proba(Z[c:])[:, 1]; clf[thr] = g
    cut = float(np.quantile(p[:m][z[c:n] == 1], .3)); fl = p[m:] >= cut; late = z[n:] == 1; R["alerts"][thr] = dict(late_share=float(late.mean()), flagged=float(fl.mean()), precision=float(late[fl].mean()), recall=float(fl[late].mean()), auc=float(roc_auc_score(late, p[m:])), cut=cut)
json.dump(R, open(f"results/{f}.json", "w"), indent=1); joblib.dump(dict(point=full, quant=qx, add=q(sx[:m]), late=clf[15], cut=R["alerts"][15]["cut"], cols=D["cols"]), f"models/{f}.pkl")
print(f, "done", round(time.time() - t0), "s", json.dumps(R["mae"]))
