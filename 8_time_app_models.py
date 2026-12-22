"""Time of one full prediction with the app's models (start, combined range, alert), one patient at a time. Run on an idle computer."""
import sys, json, time, joblib, numpy as np
sys.path.insert(0, "app"); from ranges import limits
for f in ("F1", "F2", "F3", "F4"):
    Z = joblib.load(f"app/{f}_test.pkl")["Z"]; m = joblib.load(f"models/{f}.pkl"); r = joblib.load(f"models/{f}_combined.pkl")["arrival"]; ms = []
    for i in np.random.default_rng(0).choice(len(Z), 320, replace=False):
        z = Z[i:i + 1]; t = time.perf_counter(); limits(r, z); m["point"].predict(z); m["late"].predict_proba(z); ms.append((time.perf_counter() - t) * 1000)
    p = f"results/extended/{f}_app.json"; d = json.load(open(p)); d["latency_ms"] = [float(np.median(ms[20:])), float(np.quantile(ms[20:], .95))]; json.dump(d, open(p, "w"), indent=1); print(f, d["latency_ms"])
