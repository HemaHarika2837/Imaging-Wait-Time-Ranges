"""Imaging waiting-time app (prototype). Replays held-out past exams; it is not connected to a hospital.
Run: python server.py, then open http://127.0.0.1:5050"""
import json, os, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse
import joblib, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
# Sheet F1 has ~62 exams a day and F2 ~22; the source paper gives MRI about 25 a day, so F2 is taken as MRI.
NAMES = {"F3": "CT", "F2": "MRI", "F1": "Ultrasound", "F4": "X-ray"}
FAC = {}
for f in NAMES:
    d = joblib.load(f"{HERE}/{f}_test.pkl"); m = joblib.load(f"{HERE}/../models/{f}.pkl"); m["update"] = joblib.load(f"{HERE}/../models/{f}_update.pkl")   # ranges for patients still waiting at a checkpoint
    A = np.round(d["A"]).astype(int); walk = f == "F4"; ref = A if walk else np.round(d["A"] + d["gap"]).astype(int)
    q = np.sort(m["quant"].predict(d["Z"]), 1); lo, hi = q[:, 0] - m["add"], q[:, 1] + m["add"]
    day = A // 1440; days, idx = np.unique(day, return_inverse=True); keep = [int(k) for k in range(1, len(days) - 1) if (idx == k).sum() >= 10]   # first and last days may be incomplete
    FAC[f] = dict(m=m, Z=d["Z"], y=d["y"], A=A, ref=ref, start=np.round(ref + d["y"]).astype(int), walk=walk, idx=idx, keep=keep, base=days * 1440, ok=(d["y"] >= lo) & (d["y"] <= hi), hi=hi, lo=lo)
    print(f"{NAMES[f]}: {len(A)} exams, {len(keep)} days, ranges right {FAC[f]['ok'].mean():.1%}", flush=True)

def board(f, d, t):
    """State of one facility on replay day d at minute t. Actual times appear only for exams that have started by t."""
    F = FAC[f]; k = F["keep"][d]; rows = np.flatnonzero(F["idx"] == k); base = F["base"][k]; rows = rows[F["A"][rows] - base <= t]
    out = dict(name=NAMES[f], walk_in=F["walk"], day=d, days=len(F["keep"]), t=t, patients=[], ms=None)
    if not len(rows): return out
    t0 = time.perf_counter(); Z = F["Z"][rows]; m = F["m"]
    q = np.sort(m["quant"].predict(Z), 1); p = m["point"].predict(Z); late = m["late"].predict_proba(Z)[:, 1]
    now = t - (F["ref"][rows] - base); wait = F["start"][rows] - base > t; new = {}   # minutes past the schedule (or arrival); still waiting now
    for cp, u in m["update"].items():
        k = np.flatnonzero(wait & (now >= cp) & (F["ref"][rows] + cp >= F["A"][rows]))
        if len(k):
            v = np.maximum(np.sort(u["model"].predict(Z[k]), 1), cp)
            for j, (a, b) in zip(k, v): new[j] = (cp, max(cp, float(a) - u["add"]), max(cp, float(b) + u["add"]))
    out["ms"] = (time.perf_counter() - t0) * 1000
    for n, i in enumerate(rows):
        r = int(F["ref"][i] - base); arr = int(F["A"][i] - base); st = int(F["start"][i] - base); lo = max(arr, r + float(q[n, 0]) - m["add"]); hi = max(lo, r + float(q[n, 1]) + m["add"])
        x = dict(id=n + 1, arrived=arr, scheduled=None if F["walk"] else r, low=round(lo), high=round(hi), expected=round(min(hi, max(lo, r + float(p[n])))), late=bool(late[n] >= m["cut"]), started=None, updated=None)
        if n in new: cp, a, b = new[n]; x.update(low=round(r + a), high=round(r + b), updated=r + cp, first=[x["low"], x["high"]], expected=round(min(r + b, max(r + a, x["expected"]))), late=bool(x["late"] or now[n] > 15))
        if st <= t: x["started"] = st; x["inside"] = bool(F["ok"][i])
        out["patients"].append(x)
    return out

def check(f):
    F = FAC[f]; W = 300; c = np.convolve(F["ok"].astype(float), np.ones(W) / W, "valid"); s = np.linspace(0, len(c) - 1, 60).astype(int)
    return dict(name=NAMES[f], n=len(F["y"]), window=W, coverage=float(F["ok"].mean()), width=float((F["hi"] - F["lo"]).mean()), error=float(np.abs(F["m"]["point"].predict(F["Z"]) - F["y"]).mean()), points=[[int(k + W), float(c[k])] for k in s])

class H(BaseHTTPRequestHandler):
    def reply(self, code, body, kind="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body).encode(); self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        u = urlparse(self.path); a = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/": return self.reply(200, open(f"{HERE}/index.html", "rb").read(), "text/html; charset=utf-8")
            if u.path == "/api/facilities": return self.reply(200, [dict(id=f, name=NAMES[f], days=len(FAC[f]["keep"])) for f in NAMES])
            if u.path == "/api/board":
                d, t = int(a["day"]), int(a["t"]); assert 0 <= d < len(FAC[a["f"]]["keep"]) and 0 <= t <= 1440; return self.reply(200, board(a["f"], d, t))
            if u.path == "/api/check": return self.reply(200, check(a["f"]))
        except (KeyError, ValueError, AssertionError): return self.reply(400, dict(error="Bad request"))
        self.reply(404, dict(error="Not found"))
    def log_message(self, *a): pass

if __name__ == "__main__":
    print("Open http://127.0.0.1:5050", flush=True); ThreadingHTTPServer(("127.0.0.1", 5050), H).serve_forever()
