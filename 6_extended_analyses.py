"""Ablations, error analysis and extensions for one department. Settings and methods are chosen on the first 64% of exams only.
Usage: 6_extended_analyses.py F1 <part> <folder with F1.pkl ... F4.pkl>
Parts: inputs training ranges waiting models sequence stability transfer errors
Parts for the combined range (run "ranges" and "stability" first): clevels cstability cwaiting
Parts for the two follow-up tests, with the design fixed before the results were seen: cminutes cmissing"""
import sys, json, re, time, os, joblib, numpy as np, xgboost as xgb
f, part, src = sys.argv[1:4]; T0 = time.time()
D = joblib.load(f"{src}/{f}.pkl"); R = json.load(open(f"results/{f}.json")); P, PQ = R["params"], R["params_quantile"]
y, n, A, mts = D["y"], D["n"], D["A"], D["mts"]; N = len(y); c = int(n * .8); yt = y[n:]; walk = f == "F4"; gap = np.zeros(N) if walk else mts
cols = D["cols"] + ["Prev_Wait", "Prev2_Wait", "Prev3_Wait", "Rolling5_Wait", "Rolling10_Wait", "Rolling5_Std", "Rolling10_Std"]
Z = np.column_stack([D["X"], D["safe"]]).astype("float32"); Zi = np.nan_to_num(Z); K = dict(n_jobs=2, tree_method="hist"); REF = A + gap; B = REF + y + 1   # start time, +1 min so rounding never makes it too early
nt = N - n; rb = np.random.default_rng(7); BS = [(rb.integers(0, nt - 50, int(np.ceil(nt / 50)))[:, None] + np.arange(50)).ravel()[:nt] for _ in range(1000)]
def ci(v, a=.05): m = [v[i].mean() for i in BS]; return [float(v.mean())] + [float(k) for k in np.quantile(m, [a / 2, 1 - a / 2])]
def met(p, t): e = p - t; return dict(mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())), r2=float(1 - (e ** 2).sum() / ((t - t.mean()) ** 2).sum()))
def q(s, lev=.8): s = np.sort(s); return float(s[min(len(s), int(np.ceil((len(s) + 1) * lev))) - 1])
def XR(p=P, s=42, **k): return xgb.XGBRegressor(**{**p, **K, "random_state": s, **k})
def quant(a, b, X, p=PQ, lev=.8): t = (1 - lev) / 2; return np.sort(xgb.XGBRegressor(**p, **K, random_state=42, objective="reg:quantileerror", quantile_alpha=np.array([t, 1 - t])).fit(a, b).predict(X), 1)
def score(lo, hi, t, lev=.8): return (hi - lo) + 2 / (1 - lev) * (np.maximum(lo - t, 0) + np.maximum(t - hi, 0))
def miss(Q, t): return np.maximum(Q[:, 0] - t, t - Q[:, 1])
GV = R and (None if walk else mts)
def fifths(ref, x): return np.digitize(x, np.quantile(ref, [.2, .4, .6, .8]))
def summ(lo, hi, t, g, lev=.8): ok = (t >= lo) & (t <= hi); return dict(coverage=float(ok.mean()), width=float((hi - lo).mean()), score=float(score(lo, hi, t, lev).mean()), fifths=[float(ok[g == h].mean()) for h in range(5)])
def pin(Q, t): return float(np.mean([np.maximum(a * (t - Q[:, i]), (a - 1) * (t - Q[:, i])).mean() for i, a in enumerate((.1, .9))]))
def test_groups(): return fifths(gap[n:], gap[n:]) if not walk else fifths(*(2 * [XR().fit(Z[:n], y[:n]).predict(Z[n:])]))
class QRF:   # quantile regression forest (Meinshausen)
    def __init__(s, leaf, mf, trees=200):
        from sklearn.ensemble import RandomForestRegressor; s.m = RandomForestRegressor(trees, min_samples_leaf=leaf, max_features=mf, n_jobs=2, random_state=42)
    def fit(s, X, t):
        L = s.m.fit(X, t).apply(X); s.maps = []
        for j in range(L.shape[1]): o = np.argsort(L[:, j], kind="stable"); u, k = np.unique(L[o, j], return_index=True); s.maps.append(dict(zip(u, np.split(t[o], k[1:]))))
        return s
    def predict(s, X, al=(.1, .9)):
        T = s.m.apply(X); out = np.empty((len(X), len(al)))
        for i in range(len(X)):
            v = [mp[k] for mp, k in zip(s.maps, T[i])]; w = np.concatenate([np.full(len(k), 1 / len(k)) for k in v]); v = np.concatenate(v); o = np.argsort(v); cw = np.cumsum(w[o]) / w.sum(); out[i] = v[o][np.minimum(np.searchsorted(cw, al), len(v) - 1)]
        return out
OUT = {}
def GROUPS():
    G = dict([("Time to appointment", r"Minutes_To_Scheduled|BeforeSlot|AfterSlot"), ("Recent waits and delays", r".*Delay.*|AvgWaitLast.*|AvgWaitForDay|mintime|maxtime|Median5|MostRecent.*|Prev.*_Wait|Rolling.*"), ("Exam mix", r"(Thoracic|Pediatric|Neuro|Abdominal|Vascular|Cardiac|MSK)Count|With.*Contrast.*"),
        ("Calendar and clock", r"StartTime.*|DayOfWeek|Month|DayOfYear"), ("Coming schedule", r"SchFlow.*|FutFlow.*|NumAddOns.*|NumScheduled.*|SumTimeToCompleteNext.*"), ("Rooms and exams in progress", r"NumScanners.*|SumInProgress|InProgressSize|NoneInProgress|SumTimeToCompleteInProgress|FlowCount.*|NumCompleted.*|NoneCompleted"), ("Queue", r".*")])
    left = list(range(len(cols))); o = {}
    for k, r in G.items(): o[k] = [i for i in left if re.fullmatch(r, cols[i])]; left = [i for i in left if i not in o[k]]
    return {k: v for k, v in o.items() if v}

if part == "inputs":
    def pt(M): return np.abs(np.mean([XR(s=s).fit(M[:n], y[:n]).predict(M[n:]) for s in (1, 2, 3)], 0) - yt)
    def iv(M): Q = quant(M[:c], y[:c], M[c:]); a = q(miss(Q[:n - c], y[c:n])); return score(Q[n - c:, 0] - a, Q[n - c:, 1] + a, yt)
    e0, s0 = pt(Z), iv(Z); OUT["all"] = dict(mae=float(e0.mean()), score=float(s0.mean()))
    for k, g in GROUPS().items(): M = np.delete(Z, g, 1); e, s = pt(M), iv(M); OUT[k] = dict(n=len(g), fields=[cols[i] for i in g], drop_mae=ci(e - e0), drop_score=ci(s - s0), alone=float(np.abs(XR().fit(Z[:n][:, g], y[:n]).predict(Z[n:][:, g]) - yt).mean()))
    sh = np.abs(XR().fit(Z[:n], y[:n]).get_booster().predict(xgb.DMatrix(Z[:n][::4]), pred_contribs=True)[:, :-1]).mean(0); o = np.argsort(-sh)
    OUT["top"] = {k: float(pt(Z[:, o[:k]]).mean()) for k in (5, 10, 20, 40)}
if part == "training":
    lk = np.column_stack([D["X"], D["naive"]]).astype("float32"); a, b = Z[:n], y[:n]; t = Z[n:]; S3 = (1, 2, 3)
    def av(fn): return np.mean([fn(s) for s in S3], 0)
    base = av(lambda s: XR(s=s).fit(a, b).predict(t)); E0 = np.abs(base - yt); V = {"Leaked past waits": av(lambda s: XR(s=s).fit(lk[:n], b).predict(lk[n:]))}
    for p in (1, 5): k = b <= np.quantile(b, 1 - p / 100); V[f"Longest {p}% of waits removed"] = av(lambda s: XR(s=s).fit(a[k], b[k]).predict(t))
    V["Median (absolute) loss"] = av(lambda s: XR(s=s, objective="reg:absoluteerror").fit(a, b).predict(t))
    g = lambda v: np.sign(v) * np.log1p(np.abs(v)); V["Signed-log target"] = av(lambda s: (lambda z: np.sign(z) * np.expm1(np.abs(z)))(XR(s=s).fit(a, g(b)).predict(t)))
    if not walk: mc = [0] * len(cols); mc[cols.index("Minutes_To_Scheduled")] = -1; V["Falling with time to appointment"] = av(lambda s: XR(s=s, monotone_constraints=tuple(mc)).fit(a, b).predict(t))
    w = .5 ** ((n - 1 - np.arange(n)) / (n / 2)); V["Recent exams weighted more"] = av(lambda s: XR(s=s).fit(a, b, sample_weight=w).predict(t))
    thr = float(np.median(b)) if walk else 0.; z = b > thr; C = xgb.XGBClassifier(**{**P, **K}, random_state=42).fit(a, z); pr = C.predict_proba(t)[:, 1]; hi, lo = XR().fit(a[z], b[z]).predict(t), XR().fit(a[~z], b[~z]).predict(t)
    V["Two-stage, hard choice"] = np.where(pr > .5, hi, lo); V["Two-stage, weighted by probability"] = pr * hi + (1 - pr) * lo; V["Two-stage, true group known (not usable)"] = np.where(yt > thr, hi, lo); OUT["two_stage_accuracy"] = float(((pr > .5) == (yt > thr)).mean())
    OUT["base"] = met(base, yt); OUT["variants"] = {k: dict(**met(v, yt), diff=ci(np.abs(v - yt) - E0)) for k, v in V.items()}
if part == "ranges":
    tg = test_groups(); m = n - c; cv = int(c * .8); cv2 = cv + (c - cv) // 2
    # forest settings and choice of method: inside the first 64% only
    best = (1e9, None); vs = np.arange(cv, c)[::4]
    for leaf in (5, 10, 20, 50):
        for mf in (.2, .5): e = pin(QRF(leaf, mf, 60).fit(Zi[:cv], y[:cv]).predict(Zi[vs]), y[vs]); best = min(best, (e, (leaf, mf)))
    OUT["forest_settings"] = best[1]
    def gvar(tr, lo, hi, point=None): return gap[lo:hi] if not walk else (point if point is not None else XR().fit(Z[:tr], y[:tr]).predict(Z[lo:hi]))
    def family(tr, ce, te, forest=best[1]):   # fit on [0,tr), correct on [tr,ce), report on [ce,te)
        X, t = Z[tr:te], y[tr:te]; k = ce - tr; tc, tt = t[:k], t[k:]; Q = quant(Z[:tr], y[:tr], X); F = QRF(*forest).fit(Zi[:tr], y[:tr]).predict(Zi[tr:te]); H = (Q + F) / 2; pm = XR().fit(Z[:tr], y[:tr]).predict(X); gv = gap[tr:te] if not walk else pm; gr = fifths(gv[:k], gv); O = {}
        def cor(W, a): return W[k:, 0] - a, W[k:, 1] + a
        O["Single width"] = (pm[k:] - q(np.abs(tc - pm[:k])), pm[k:] + q(np.abs(tc - pm[:k]))); O["Quantile model, no correction"] = (Q[k:, 0], Q[k:, 1]); O["Quantile model + correction"] = cor(Q, q(miss(Q[:k], tc)))
        O["Quantile model + separate correction of each limit"] = (Q[k:, 0] - q(Q[:k, 0] - tc, .9), Q[k:, 1] + q(tc - Q[:k, 1], .9))
        def bygroup(W): a = np.array([q(miss(W[:k][gr[:k] == h], tc[gr[:k] == h])) for h in range(5)])[gr[k:]]; return cor(W, a)
        O["Quantile model + correction in each fifth"] = bygroup(Q); O["Tuned forest, no correction"] = (F[k:, 0], F[k:, 1]); O["Tuned forest + correction"] = cor(F, q(miss(F[:k], tc))); O["Average of both + correction"] = cor(H, q(miss(H[:k], tc))); O["Average of both + correction in each fifth"] = bygroup(H)
        sep = lambda W: (W[k:, 0] - q(W[:k, 0] - tc, .9), W[k:, 1] + q(tc - W[:k, 1], .9)); O["Tuned forest + separate correction of each limit"] = sep(F); O["Average of both + separate correction of each limit"] = sep(H)
        h = tr // 2; s1 = np.concatenate([np.abs(y[h:tr] - XR().fit(Z[:h], y[:h]).predict(Z[h:tr]))]); sg = np.maximum(XR(PQ).fit(Z[h:tr], s1).predict(X), 1.); r = q(np.abs(tc - pm[:k]) / sg[:k]); O["Point model with predicted error size"] = (pm[k:] - r * sg[k:], pm[k:] + r * sg[k:])
        for z in (250, 500, 1000): O[f"Quantile model + correction from latest {z} exams"] = cor(Q, q(miss(Q[k - z:k], tc[-z:])))
        return O, tt
    V, vt = family(cv, cv2, c); vg = fifths(gap[cv2:c], gap[cv2:c]) if not walk else fifths(*(2 * [XR().fit(Z[:cv], y[:cv]).predict(Z[cv2:c])])); OUT["validation"] = {k: summ(*v, vt, vg) for k, v in V.items()}
    O, _ = family(c, n, N); OUT["test"] = {k: dict(**summ(*v, yt, tg), gain_vs_single=ci(score(*O["Single width"], yt) - score(*v, yt)), gain_vs_forest=ci(score(*O["Tuned forest, no correction"], yt) - score(*v, yt)), coverage_ci=ci(((yt >= v[0]) & (yt <= v[1])).astype(float)), gain_vs_single_holm=ci(score(*O["Single width"], yt) - score(*v, yt), .0125)) for k, v in O.items()}
    BEST = "Average of both + separate correction of each limit"; OUT["combined_vs_corrected_forest"] = ci(score(*O["Tuned forest + correction"], yt) - score(*O[BEST], yt)); OUT["combined_vs_quantile"] = ci(score(*O["Quantile model + correction"], yt) - score(*O[BEST], yt)); lo, hi = O[BEST]; OUT["combined_outcome"] = {o: float(((yt >= lo) & (yt <= hi))[g].mean()) for o, g in {"early (< 0)": yt < 0, "0 to 15": (yt >= 0) & (yt <= 15), "15 to 30": (yt > 15) & (yt <= 30), "> 30": yt > 30}.items() if g.sum() >= 30}
    s = score(*O["Quantile model + correction"], yt); OUT["average_vs_quantile"] = ci(s - score(*O["Average of both + correction"], yt)); OUT["average_vs_tuned_corrected_forest"] = ci(score(*O["Tuned forest + correction"], yt) - score(*O["Average of both + correction"], yt))
    np.savez_compressed(f"results/{f}_ranges.npz", **{k: np.column_stack(O[k]).astype("float32") for k in ("Single width", "Quantile model + correction", "Average of both + correction", "Average of both + separate correction of each limit")})
    G = {"early (< 0)": yt < 0, "0 to 15": (yt >= 0) & (yt <= 15), "15 to 30": (yt > 15) & (yt <= 30), "> 30": yt > 30}; pm = XR().fit(Z[:c], y[:c]).predict(Z[c:]); OUT["levels"] = {}
    for lev in (.8, .9, .95):
        Q = quant(Z[:c], y[:c], Z[c:], lev=lev); a = q(miss(Q[:m], y[c:n]), lev); r = q(np.abs(y[c:n] - pm[:m]), lev)
        OUT["levels"][str(lev)] = {k: dict(**summ(l, h, yt, tg, lev), outcome={o: float(((yt >= l) & (yt <= h))[g].mean()) for o, g in G.items() if g.sum() >= 30}) for k, (l, h) in dict(single=(pm[m:] - r, pm[m:] + r), own=(Q[m:, 0] - a, Q[m:, 1] + a)).items()}
if part in ("waiting", "cwaiting", "cminutes"):   # update the range for patients who are still waiting at a checkpoint
    o = np.argsort(B, kind="stable"); Bs, ys = B[o], y[o]
    def live(t):   # state of the queue at the checkpoint, from exams that have started by then
        W = np.full((N, 6), np.nan, "float32")
        for i in range(N):
            now = REF[i] + t; a = max(0, i - 200); j = np.arange(a, i); j = j[(A[j] > A[i] - 720)]; k = np.arange(i + 1, min(N, i + 200)); k = k[A[k] <= now]; p = np.searchsorted(Bs, now, side="left"); r = ys[max(0, p - 5):p]
            W[i] = [(B[j] >= now).sum(), (B[k] < now).sum(), (B[k] >= now).sum(), p - np.searchsorted(Bs, now - 30), r.mean() if len(r) else np.nan, min(now - Bs[p - 1], 720) if p else np.nan]
        return W
if part == "waiting":
    Q0 = quant(Z[:c], y[:c], Z[c:]); a0 = q(miss(Q0[:n - c], y[c:n])); lo0, hi0 = Q0[n - c:, 0] - a0, Q0[n - c:, 1] + a0; p0 = XR().fit(Z[:n], y[:n]).predict(Z[n:])
    for t in ((10, 20, 30) if walk else (0, 15, 30)):
        w = (y > t) & (REF + t >= A); L = np.column_stack([Z, live(t)]); I = np.arange(N); tr, ca, te = I[w & (I < c)], I[w & (I >= c) & (I < n)], I[w & (I >= n)]; v = y[te]; r = dict(n=len(te), n_train=len(tr), n_correct=len(ca)); s = te - n
        ok = (v >= lo0[s]) & (v <= hi0[s]); r["arrival range"] = dict(coverage=float(ok.mean()), width=float((hi0[s] - np.minimum(np.maximum(lo0[s], t), hi0[s])).mean()), mae=float(np.abs(np.maximum(p0[s], t) - v).mean()), passed=float((hi0[s] < t).mean()), score=float(score(np.maximum(lo0[s], t), np.maximum(hi0[s], t), v).mean()))
        for nm, M in (("updated, waiting time only", Z), ("updated, waiting time and queue", L)):
            Q = np.maximum(quant(M[tr], y[tr], M[np.r_[ca, te]]), t); a = q(miss(Q[:len(ca)], y[ca])); Q = Q[len(ca):]; lo, hi = np.maximum(Q[:, 0] - a, t), np.maximum(Q[:, 1] + a, t); md = np.maximum(XR(PQ, objective="reg:absoluteerror").fit(M[np.r_[tr, ca]], y[np.r_[tr, ca]]).predict(M[te]), t)
            r[nm] = dict(coverage=float(((v >= lo) & (v <= hi)).mean()), width=float((hi - lo).mean()), mae=float(np.abs(md - v).mean()), score=float(score(lo, hi, v).mean()))
            bi = np.random.default_rng(7); nb = max(1, len(v) // 20); d = score(np.maximum(lo0[s], t), np.maximum(hi0[s], t), v) - score(lo, hi, v); r[nm]["gain"] = [float(d.mean())] + [float(k) for k in np.quantile([d[(bi.integers(0, len(v) - 19, nb)[:, None] + np.arange(20)).ravel()].mean() for _ in range(1000)], [.025, .975])]
        OUT[str(t)] = r
if part.startswith("c"):   # combined range: average of boosted limits and forest limits, each limit corrected on its own
    AV = "Average of both + separate correction of each limit"; FS = json.load(open(f"results/extended/{f}_ranges.json"))["forest_settings"]
    def sep(H, k, t, lev=.8): b = 1 - (1 - lev) / 2; return H[k:, 0] - q(H[:k, 0] - t, b), H[k:, 1] + q(t - H[:k, 1], b)   # first k rows correct, the rest are reported
if part == "clevels":
    tg = test_groups(); m = n - c; al = (.025, .05, .1, .9, .95, .975); W = QRF(*FS).fit(Zi[:c], y[:c]).predict(Zi[c:], al); G = {"early (< 0)": yt < 0, "0 to 15": (yt >= 0) & (yt <= 15), "15 to 30": (yt > 15) & (yt <= 30), "> 30": yt > 30}
    for lev, i in ((.8, 2), (.9, 1), (.95, 0)):
        l, h = sep((quant(Z[:c], y[:c], Z[c:], lev=lev) + W[:, [i, 5 - i]]) / 2, m, y[c:n], lev); OUT[str(lev)] = dict(**summ(l, h, yt, tg, lev), below=float((yt < l).mean()), above=float((yt > h).mean()), median_above=float(np.median((yt - h)[yt > h])), outcome={o: float(((yt >= l) & (yt <= h))[g].mean()) for o, g in G.items() if g.sum() >= 30})
    ref = json.load(open(f"results/extended/{f}_ranges.json"))["test"][AV]; assert abs(OUT["0.8"]["score"] - ref["score"]) < 1e-3, (OUT["0.8"]["score"], ref["score"])
if part == "cstability":   # same periods, groups and boosted settings as "stability"; forest settings are chosen again in each period too
    rng = np.random.default_rng(42); OUT["periods"] = []; old = json.load(open(f"results/extended/{f}_stability.json"))["periods"]
    def draw(): return dict(n_estimators=int(rng.choice([200, 300, 500])), max_depth=int(rng.integers(3, 8)), learning_rate=float(rng.choice([.02, .03, .05, .08])), subsample=float(rng.choice([.7, .8, 1.])), colsample_bytree=float(rng.choice([.4, .6, .8])), min_child_weight=int(rng.choice([1, 5, 20, 50])))
    for a, b, w in zip((.5, .6, .7, .8, .9), (.6, .7, .8, .9, 1), old):
        a, b = int(N * a), int(N * b); k = int(a * .8); h = int(k * .8); C = [draw() for _ in range(8)]; pq = min(C, key=lambda g: pin(quant(Z[:h], y[:h], Z[h:k], g), y[h:k])); v = y[a:b]; vs = np.arange(h, k)[::6]
        leaf = min((5, 10, 20, 50), key=lambda l: pin(QRF(l, .5, 40).fit(Zi[:h], y[:h]).predict(Zi[vs]), y[vs])); Q = quant(Z[:k], y[:k], Z[k:b], pq); H = (Q + QRF(leaf, .5).fit(Zi[:k], y[:k]).predict(Zi[k:b])) / 2
        if walk: p = min(C, key=lambda g: np.abs(XR(g).fit(Z[:h], y[:h]).predict(Z[h:k]) - y[h:k]).mean()); g = fifths(*(2 * [XR(p).fit(Z[:a], y[:a]).predict(Z[a:b])]))
        else: g = fifths(gap[a:b], gap[a:b])
        e = q(miss(Q[:a - k], y[k:a])); chk = summ(Q[a - k:, 0] - e, Q[a - k:, 1] + e, v, g); assert abs(chk["score"] - w["own"]["score"]) < 1e-3 and np.allclose(chk["fifths"], w["own"]["fifths"]), "does not match the stability part"
        OUT["periods"].append(dict(**{z: w[z] for z in ("train", "test", "mae", "guess", "single", "own")}, leaf=leaf, combined=summ(*sep(H, a - k, y[k:a]), v, g))); print(f, len(OUT["periods"]), round(time.time() - T0), flush=True)
if part == "cwaiting":
    z = np.load(f"results/{f}_ranges.npz")[AV]; lo0, hi0 = z[:, 0].astype(float), z[:, 1].astype(float); p0 = XR().fit(Z[:n], y[:n]).predict(Z[n:])
    for t in ((10, 20, 30) if walk else (0, 15, 30)):
        w = (y > t) & (REF + t >= A); L = np.column_stack([Z, live(t)]); I = np.arange(N); tr, ca, te = I[w & (I < c)], I[w & (I >= c) & (I < n)], I[w & (I >= n)]; v = y[te]; s = te - n; r = dict(n=len(te), n_train=len(tr), n_correct=len(ca)); ok = (v >= lo0[s]) & (v <= hi0[s]); s0 = score(np.maximum(lo0[s], t), np.maximum(hi0[s], t), v)
        r["arrival range"] = dict(coverage=float(ok.mean()), width=float((hi0[s] - np.minimum(np.maximum(lo0[s], t), hi0[s])).mean()), mae=float(np.abs(np.maximum(p0[s], t) - v).mean()), passed=float((hi0[s] < t).mean()), score=float(s0.mean()))
        for nm, M in (("updated, waiting time only", Z), ("updated, waiting time and queue", L)):
            u = np.r_[ca, te]; Mi = np.nan_to_num(M); H = np.maximum((quant(M[tr], y[tr], M[u]) + QRF(*FS).fit(Mi[tr], y[tr]).predict(Mi[u])) / 2, t); lo, hi = sep(H, len(ca), y[ca]); lo, hi = np.maximum(lo, t), np.maximum(hi, t); md = np.maximum(XR(PQ, objective="reg:absoluteerror").fit(M[np.r_[tr, ca]], y[np.r_[tr, ca]]).predict(M[te]), t)
            bi = np.random.default_rng(7); nb = max(1, len(v) // 20); d = s0 - score(lo, hi, v); r[nm] = dict(coverage=float(((v >= lo) & (v <= hi)).mean()), width=float((hi - lo).mean()), mae=float(np.abs(md - v).mean()), score=float(score(lo, hi, v).mean()), gain=[float(d.mean())] + [float(k) for k in np.quantile([d[(bi.integers(0, len(v) - 19, nb)[:, None] + np.arange(20)).ravel()].mean() for _ in range(1000)], [.025, .975])])
        OUT[str(t)] = r
if part == "models":
    from sklearn.ensemble import RandomForestRegressor; from sklearn.tree import DecisionTreeRegressor; from sklearn.linear_model import Ridge; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler; from sklearn.model_selection import TimeSeriesSplit; from catboost import CatBoostRegressor
    rng = np.random.default_rng(42); folds = list(TimeSeriesSplit(5).split(Z[:c]))
    mk = dict(ridge=lambda g: make_pipeline(StandardScaler(), Ridge(g["alpha"])), tree=lambda g: DecisionTreeRegressor(random_state=42, **g), forest=lambda g: RandomForestRegressor(200, n_jobs=2, random_state=42, **g), catboost=lambda g: CatBoostRegressor(random_seed=42, verbose=0, thread_count=2, allow_writing_files=False, **g))
    grid = dict(ridge=[dict(alpha=a) for a in (.1, 1, 10, 100, 1000, 5000)], tree=[dict(max_depth=d, min_samples_leaf=l) for d in (4, 6, 8, 12) for l in (20, 100)], forest=[dict(min_samples_leaf=l, max_features=m, max_samples=.5) for l in (5, 20) for m in (.2, .5)], catboost=[dict(iterations=int(rng.choice([300, 600])), depth=int(rng.integers(4, 8)), learning_rate=float(rng.choice([.03, .05, .08])), l2_leaf_reg=float(rng.choice([1, 3, 10]))) for _ in range(8)])
    pr, OUT["settings"], tm = {}, {}, {}
    for k, gs in grid.items():
        fo = folds[2:] if k in ("forest", "catboost") else folds; g = min(gs, key=lambda g: np.mean([np.abs(mk[k](g).fit(Zi[a], y[a]).predict(Zi[b]) - y[b]).mean() for a, b in fo])); OUT["settings"][k] = g; t = time.time(); pr[k] = mk[k](g).fit(Zi[:n], y[:n]).predict(Zi[n:]); tm[k] = time.time() - t; print(f, k, g, round(time.time() - T0), flush=True)
    t = time.time(); mx = XR().fit(Z[:n], y[:n]); tm["xgboost"] = time.time() - t; pr["xgboost"] = mx.predict(Z[n:]); pr["average of xgboost and catboost"] = (pr["xgboost"] + pr["catboost"]) / 2
    pr["mean"] = np.full(nt, y[:n].mean()); pr["median"] = np.full(nt, np.median(y[:n])); s = D["safe"][n:]; pr["last known wait"] = s[:, 0]; pr["mean of last five known waits"] = s[:, 3]
    if not walk: j = [cols.index("Minutes_To_Scheduled")]; pr["time to appointment only"] = XR(max_depth=3).fit(Z[:n][:, j], y[:n]).predict(Z[n:][:, j])
    e = np.abs(pr["xgboost"] - yt); OUT["test"] = {k: dict(**met(v, yt), diff_vs_xgboost=ci(np.abs(v - yt) - e)) for k, v in pr.items()}; OUT["fit_seconds"] = tm
    W = {k: [] for k in ("mean", "last known wait", "ridge", "forest", "catboost", "xgboost")}
    for a, b in zip((.5, .6, .7, .8, .9), (.6, .7, .8, .9, 1)):
        a, b = int(N * a), int(N * b); v = y[a:b]
        for k in W: W[k].append(float(np.abs((y[:a].mean() if k == "mean" else D["safe"][a:b, 0] if k == "last known wait" else XR().fit(Z[:a], y[:a]).predict(Z[a:b]) if k == "xgboost" else mk[k](OUT["settings"][k]).fit(Zi[:a], y[:a]).predict(Zi[a:b])) - v).mean()))
    OUT["periods"] = W; mq = joblib.load(f"models/{f}.pkl"); L = []
    for i in range(300): t = time.perf_counter(); mq["point"].predict(Z[n + i:n + i + 1]); mq["quant"].predict(Z[n + i:n + i + 1]); mq["late"].predict_proba(Z[n + i:n + i + 1]); L.append((time.perf_counter() - t) * 1000)
    OUT["latency_ms"] = [float(np.median(L)), float(np.quantile(L, .95))]
if part == "sequence":
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"; import tensorflow as tf; from sklearn.preprocessing import StandardScaler; tf.config.threading.set_intra_op_parallelism_threads(3); tf.config.threading.set_inter_op_parallelism_threads(1)
    X = np.clip(StandardScaler().fit(Zi[:n]).transform(Zi), -8, 8).astype("float32"); w = 5; S = lambda a, b: np.lib.stride_tricks.sliding_window_view(X[a - w + 1:b], w, 0).transpose(0, 2, 1).copy(); a, b = S(w - 1, n), S(n, N); ty = y[w - 1:n].astype("float32"); mu, sd = ty.mean(), ty.std(); k = int(len(a) * .85)
    for cell in ("LSTM", "SimpleRNN"):
        o = []
        for s in range(3):
            tf.keras.utils.set_random_seed(s); m = tf.keras.Sequential([tf.keras.layers.Input((w, X.shape[1])), getattr(tf.keras.layers, cell)(64), tf.keras.layers.Dense(32, activation="relu"), tf.keras.layers.Dense(1)]); m.compile("adam", "mae"); m.fit(a[:k], (ty[:k] - mu) / sd, validation_data=(a[k:], (ty[k:] - mu) / sd), epochs=20, batch_size=128, verbose=0, callbacks=[tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)]); o.append(met(m.predict(b, verbose=0, batch_size=1024).ravel() * sd + mu, yt))
        OUT[cell] = {h: [float(np.mean([z[h] for z in o])), float(np.std([z[h] for z in o], ddof=1))] for h in o[0]}
if part == "stability":   # settings are chosen again inside each period's own training data
    rng = np.random.default_rng(42); OUT["periods"] = []
    def draw(): return dict(n_estimators=int(rng.choice([200, 300, 500])), max_depth=int(rng.integers(3, 8)), learning_rate=float(rng.choice([.02, .03, .05, .08])), subsample=float(rng.choice([.7, .8, 1.])), colsample_bytree=float(rng.choice([.4, .6, .8])), min_child_weight=int(rng.choice([1, 5, 20, 50])))
    for a, b in zip((.5, .6, .7, .8, .9), (.6, .7, .8, .9, 1)):
        a, b = int(N * a), int(N * b); k = int(a * .8); h = int(k * .8); C = [draw() for _ in range(8)]; p = min(C, key=lambda g: np.abs(XR(g).fit(Z[:h], y[:h]).predict(Z[h:k]) - y[h:k]).mean()); pq = min(C, key=lambda g: pin(quant(Z[:h], y[:h], Z[h:k], g), y[h:k])); v = y[a:b]
        pm = XR(p).fit(Z[:k], y[:k]).predict(Z[k:b]); r = q(np.abs(y[k:a] - pm[:a - k])); Q = quant(Z[:k], y[:k], Z[k:b], pq); e = q(miss(Q[:a - k], y[k:a])); full = XR(p).fit(Z[:a], y[:a]).predict(Z[a:b]); g = fifths(*(2 * [gap[a:b] if not walk else full])); u = slice(a - k, None)
        OUT["periods"].append(dict(train=a, test=b - a, mae=met(full, v)["mae"], guess=float(np.abs(y[:a].mean() - v).mean()), single=summ(pm[u] - r, pm[u] + r, v, g), own=summ(Q[u, 0] - e, Q[u, 1] + e, v, g)))
if part == "transfer":   # settings come from the other departments, so nothing is tuned on the new one
    O = {g: joblib.load(f"{src}/{g}.pkl") for g in ("F1", "F2", "F3") if g != f}; big = max(O, key=lambda g: O[g]["n"]); PD = json.load(open(f"results/{big}.json"))["params"]; OUT["settings_from"] = big
    SX = np.vstack([np.column_stack([v["X"], v["safe"]])[:v["n"]] for v in O.values()]).astype("float32"); SY = np.concatenate([v["y"][:v["n"]] for v in O.values()]); fit = lambda a, b, **k: float(np.abs(XR(PD).fit(a, b, **k).predict(Z[n:]) - yt).mean()); OUT["others_only"] = fit(SX, SY); OUT["curve"] = []
    for k in (250, 500, 1000, 2000, 5000):
        lo, mi = [], []
        for s in np.linspace(0, n - k, 5).astype(int): i = slice(s, s + k); lo.append(fit(Z[i], y[i])); mi.append(fit(np.vstack([SX, Z[i]]), np.r_[SY, y[i]], sample_weight=np.r_[np.full(len(SY), .5 * k / len(SY) + 1e-3), np.ones(k)]))
        OUT["curve"].append(dict(k=k, local=[float(np.mean(lo)), min(lo), max(lo)], pooled=[float(np.mean(mi)), min(mi), max(mi)], pooled_wins=int(np.sum(np.array(mi) < np.array(lo)))))
if part == "errors":
    from sklearn.tree import DecisionTreeRegressor; from scipy.stats import mannwhitneyu, spearmanr
    z = np.load(f"results/{f}_test_predictions.npz"); p, lo, hi = z["point"], z["lo_own"], z["hi_own"]; e = p - yt; ae = np.abs(e); X = Z[n:]; col = lambda k: X[:, cols.index(k)]
    d = lambda g: dict(n=int(g.sum()), mae=float(ae[g].mean()), rmse=float(np.sqrt((e[g] ** 2).mean())), bias=float(e[g].mean()), coverage=float(((yt >= lo) & (yt <= hi))[g].mean()), width=float((hi - lo)[g].mean()), wait=float(yt[g].mean()))
    OUT["all"] = d(np.ones(nt, bool)); OUT["over_share"] = float((e > 0).mean()); edges = np.quantile(yt, np.arange(0, 1.01, .1)); de = np.argsort(np.argsort(yt, kind="stable"), kind="stable") * 10 // nt; OUT["decile"] = [dict(lo=float(yt[de == i].min()), hi=float(yt[de == i].max()), **d(de == i)) for i in range(10)]
    dp = np.argsort(np.argsort(p, kind="stable"), kind="stable") * 10 // nt; OUT["calibration"] = [[float(p[dp == i].mean()), float(yt[dp == i].mean())] for i in range(10)]
    hr = ((A[n:] % 1440) // 60).astype(int); OUT["hour"] = {int(h): d(hr == h) for h in np.unique(hr) if (hr == h).sum() >= 100}; dw = col("DayOfWeek").astype(int)   # the released dates are shifted, so the supplied field is used
    OUT["weekday"] = {int(h): d(dw == h) for h in np.unique(dw) if (dw == h).sum() >= 100}
    lq = col("LineCount0"); OUT["queue"] = [d(fifths(lq, lq + 1e-6 * np.arange(nt) / nt) == h) if (fifths(lq, lq + 1e-6 * np.arange(nt) / nt) == h).any() else None for h in range(5)]; g = gap[n:] if not walk else p; OUT["arrival_group"] = [d(fifths(g, g) == h) for h in range(5)]; OUT["arrival_group_mean"] = [float(g[fifths(g, g) == h].mean()) for h in range(5)]
    cut = np.quantile(ae, .9); H = ae > cut; OUT["high_cut"] = float(cut); OUT["high_share_of_error"] = float(ae[H].sum() / ae.sum()); names = [k for k in ("Minutes_To_Scheduled", "LineCount0", "AheadCount", "NumScannersUsedToday", "InProgressSize", "AvgDelayForDay", "SumDelayWaitingByExamCode", "NumCompletedToday", "FlowCount2") if k in cols]
    OUT["high_vs_rest"] = {k: dict(high=float(col(k)[H].mean()), rest=float(col(k)[~H].mean()), p=float(min(1, mannwhitneyu(col(k)[H], col(k)[~H]).pvalue * len(names))), rho=float(spearmanr(col(k), ae)[0])) for k in names}
    t = DecisionTreeRegressor(max_depth=3, min_samples_leaf=max(100, nt // 40), random_state=0).fit(np.nan_to_num(X), ae); o = np.argsort(-t.feature_importances_)[:5]; OUT["tree"] = dict(importance=[[cols[i], float(t.feature_importances_[i])] for i in o], root=[cols[t.tree_.feature[0]], float(t.tree_.threshold[0])], leaves=[float(v) for v in np.sort(t.tree_.value[t.tree_.children_left == -1].ravel())])
    OUT["misses"] = dict(below=float((yt < lo).mean()), above=float((yt > hi).mean()), median_below=float(np.median((lo - yt)[yt < lo])), median_above=float(np.median((yt - hi)[yt > hi])))
    mdl = XR().fit(Z[:n], y[:n]); sv = mdl.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]; i = int(np.abs(sv).mean(0).argmax()); r = np.random.default_rng(1).choice(nt, 1500, replace=False); OUT["dependence"] = dict(field=cols[i], x=[float(v) for v in X[r, i]], shap=[float(v) for v in sv[r, i]]); OUT["autocorrelation_lag1"] = float(np.corrcoef(e[:-1], e[1:])[0, 1])
if part == "cminutes":   # ranges between the checkpoints: keep the last one, or use one model that takes the minutes waited as an input
    z = np.load(f"results/{f}_ranges.npz")[AV].astype(float); I = np.arange(N); CP = (10, 20, 30) if walk else (0, 15, 30); GR = tuple(range(5, 31, 5)) if walk else tuple(range(0, 46, 5)); OFF = (7, 12, 17, 22, 27) if walk else (3, 8, 12, 18, 22, 27, 33, 38, 42)
    def at(t): return (y > t) & (REF + t >= A)
    LV = {t: np.column_stack([Z, live(t), np.full(N, t, "float32")]) for t in sorted(set(GR + OFF + CP))}; print(f, "queue states", round(time.time() - T0), flush=True)
    hold = {0: z} if not walk else {}; arr = z; held = {}
    for t in CP:
        w = at(t); tr, ca, te = I[w & (I < c)], I[w & (I >= c) & (I < n)], I[w & (I >= n)]; M = LV[t][:, :-1]; Mi = np.nan_to_num(M); u = np.r_[ca, te]; H = np.maximum((quant(M[tr], y[tr], M[u]) + QRF(*FS).fit(Mi[tr], y[tr]).predict(Mi[u])) / 2, t); lo, hi = sep(H, len(ca), y[ca]); q_ = np.full((nt, 2), np.nan); q_[te - n] = np.column_stack([np.maximum(lo, t), np.maximum(hi, t)]); held[t] = q_
        ref = json.load(open(f"results/extended/{f}_cwaiting.json"))[str(t)]["updated, waiting time and queue"]; v = y[te]; assert abs(score(q_[te - n, 0], q_[te - n, 1], v).mean() - ref["score"]) < 1e-3, "does not match cwaiting"
    tr = [I[at(t) & (I < c)] for t in GR]; X = np.vstack([LV[t][i] for t, i in zip(GR, tr)]); v = np.concatenate([y[i] for i in tr]); Xi = np.nan_to_num(X); OUT["rows"] = len(v); OUT["minutes"] = {}
    qm = xgb.XGBRegressor(**PQ, **K, random_state=42, objective="reg:quantileerror", quantile_alpha=np.array([.1, .9])).fit(X, v); fm = QRF(*FS).fit(Xi, v); print(f, "any-minute model", len(v), round(time.time() - T0), flush=True)
    for t in sorted(LV):
        w = at(t); ca, te = I[w & (I >= c) & (I < n)], I[w & (I >= n)]
        if len(te) < 200 or len(ca) < 50: continue
        u = np.r_[ca, te]; M = LV[t][u]; H = np.maximum((np.sort(qm.predict(M), 1) + fm.predict(np.nan_to_num(M))) / 2, t); lo, hi = sep(H, len(ca), y[ca]); s = te - n; v = y[te]; k = max([p for p in CP if p <= t], default=None); L0 = arr[s] if k is None else np.where(np.isnan(held[k][s]), arr[s], held[k][s])
        r = dict(n=len(te), n_correct=len(ca), trained=t in GR, checkpoint=k); V = {"arrival range": arr[s], "last checkpoint": L0, "any minute": np.column_stack([lo, hi])}; e = {}
        for nm, h in V.items(): l, g = np.maximum(h[:, 0], t), np.maximum(h[:, 1], t); e[nm] = score(l, g, v); r[nm] = dict(coverage=float(((v >= l) & (v <= g) & (h[:, 1] >= t)).mean()), width=float((g - l).mean()), score=float(e[nm].mean()), passed=float((h[:, 1] < t).mean()))
        bi = np.random.default_rng(7); nb = max(1, len(v) // 20); d = e["last checkpoint"] - e["any minute"]; r["gain"] = [float(d.mean())] + [float(k) for k in np.quantile([d[(bi.integers(0, len(v) - 19, nb)[:, None] + np.arange(20)).ravel()].mean() for _ in range(1000)], [.025, .975])]; OUT["minutes"][str(t)] = r
if part == "cmissing":   # inputs missing at use: gaps are filled with training medians, and the correction is kept or recomputed for the same missing inputs
    tg = test_groups(); m = n - c; med = np.nanmedian(Z[:c], 0); qm = xgb.XGBRegressor(**PQ, **K, random_state=42, objective="reg:quantileerror", quantile_alpha=np.array([.1, .9])).fit(Z[:c], y[:c]); fm = QRF(*FS).fit(Zi[:c], y[:c]); pm = XR().fit(Z[:n], y[:n]); rg = np.random.default_rng(42); b = y[c:n]
    def H_(M): return (np.sort(qm.predict(M), 1) + fm.predict(np.nan_to_num(M))) / 2
    H0 = H_(Z[c:]); qa, qb = q(H0[:m, 0] - b, .9), q(b - H0[:m, 1], .9); base = summ(H0[m:, 0] - qa, H0[m:, 1] + qb, yt, tg); ref = json.load(open(f"results/extended/{f}_ranges.json"))["test"][AV]; assert abs(base["score"] - ref["score"]) < 1e-3; OUT["complete"] = dict(mae=met(pm.predict(Z[n:]), yt)["mae"], kept=base, guess=float(np.abs(y[:n].mean() - yt).mean()))
    SC = {f"Random {p}%": p / 100 for p in (10, 30)}; SC.update({k: g for k, g in GROUPS().items()})
    for nm, g in SC.items():
        M = Z[c:].copy(); X_ = rg.random(M.shape) < g if isinstance(g, float) else np.isin(np.arange(M.shape[1]), g)[None].repeat(len(M), 0); M = np.where(X_, med, M).astype("float32"); H = H_(M)
        OUT[nm] = dict(share=float(X_.mean()), mae=met(pm.predict(M[m:]), yt)["mae"], kept=summ(H[m:, 0] - qa, H[m:, 1] + qb, yt, tg), matched=summ(*sep(H, m, b), yt, tg)); print(f, nm, round(time.time() - T0), flush=True)
os.makedirs("results/extended", exist_ok=True); json.dump(OUT, open(f"results/extended/{f}_{part}.json", "w"), indent=1); print(f, part, "done", round(time.time() - T0), "s", flush=True)
