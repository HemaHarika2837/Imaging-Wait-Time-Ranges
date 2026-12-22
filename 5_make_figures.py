"""All figures of the four-department paper except the app screenshots (Fig13), drawn from results/. Usage: 5_make_figures.py [figure numbers]"""
import os, sys, json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, Circle
from matplotlib.lines import Line2D
OUT = "figures"; os.makedirs(OUT, exist_ok=True); MM = 1 / 25.4
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6})
FAC = {"F2": "MRI", "F1": "Ultrasound", "F3": "CT", "F4": "X-ray"}
R = {f: json.load(open(f"results/{f}.json")) for f in FAC}; S = {f: json.load(open(f"results/{f}_supporting.json")) for f in FAC}; Q = {f: np.load(f"results/{f}_test_predictions.npz") for f in FAC}
X = lambda f, p: json.load(open(f"results/extended/{f}_{p}.json")); ONLY = [int(k) for k in sys.argv[1:]]
SAME, OWN = "Same range for all", "XGBoost quantiles + conformal"; CS, CO = "#8c8c8c", "#0f6650"
# (border and title, fill)
PERSON, DATA, ML, TEST = ("#b45309", "#fef0dc"), ("#1d5fa6", "#e3eefa"), ("#0f766e", "#daf2ee"), ("#6b3fa0", "#eee7f8")
INK = "#475569"

def canvas(w, h):
    fig = plt.figure(figsize=(w * MM, h * MM)); ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off"); return fig, ax
def box(ax, x, y, w, h, title, detail="", kind=DATA, ts=8, ds=6.8, num=None, fc=None):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc or kind[1], ec=kind[0], lw=.9))
    if detail:
        n = detail.count("\n") + 1; th = ts * .36; dh = n * ds * .42; top = y + h / 2 + (th + dh + 1.3) / 2
        ax.text(x + w / 2, top - th / 2, title, ha="center", va="center", fontsize=ts, fontweight="bold", color=kind[0])
        ax.text(x + w / 2, top - th - 1.3 - dh / 2, detail, ha="center", va="center", fontsize=ds, linespacing=1.15, color="#222222")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=ts, linespacing=1.15, color="#222222")
    if num:
        ax.add_patch(Circle((x, y + h), 2.3, fc=kind[0], ec="white", lw=.8, zorder=5))
        ax.text(x, y + h - .1, num, ha="center", va="center", fontsize=6.6, fontweight="bold", color="white", zorder=6)
def diamond(ax, cx, cy, w, h, text, kind=DATA):
    ax.add_patch(Polygon([(cx - w / 2, cy), (cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2)], closed=True, fc="white", ec=kind[0], lw=.9))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=6.2, linespacing=1.1, color="#222222")
def arrow(ax, pts, dash=False, color=INK):
    ls = (0, (3, 2)) if dash else "-"
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=1, ls=ls, solid_capstyle="projecting")
    ax.annotate("", pts[-1], pts[-2], arrowprops=dict(arrowstyle="-|>", lw=1, color=color, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=7))
def save(fig, n):
    if ONLY and n not in ONLY: return
    fig.savefig(os.path.join(OUT, f"Fig{n}.png"), dpi=600, facecolor="white"); plt.close(fig)


# ======================= Fig 1: architecture =======================
W, H = 174, 133
fig, ax = canvas(W, H)
bw, bh, gap = 35.5, 18, 8; C = [4 + i * (bw + gap) for i in range(4)]; M = [c + bw / 2 for c in C]; R4, R3, R2, R1 = 4, 30, 69, 104
for y, h, t in [(64, 68, "A   When a patient arrives (intended use, tested on past records)"), (1, 57, "B   How each department's models are built beforehand")]:
    ax.add_patch(Rectangle((1, y), 172, h, fc="#fbfbfb", ec="#c4c4c4", lw=.6)); ax.text(4, y + h - 3.6, t, ha="left", va="center", fontsize=8.6, fontweight="bold", color="#222222")
for i, y, t, d, k, m in [(0, R1, "Patient arrives", "For MRI, ultrasound,\nCT or X-ray", PERSON, "1"), (1, R1, "Radiology system", "Records arrival, schedule\nand exam start times", DATA, "2"),
    (2, R1, "Queue snapshot", "Patients waiting, delays,\nscanners in use right now", DATA, "3"), (3, R1, "Feature builder", "93 inputs (X-ray: 64), all\nknown at arrival", DATA, "4"),
    (3, R2, "Prediction models", "Expected start, low and\nhigh limits, chance of delay", ML, "5"), (2, R2, "Range correction", "Adjusts the limits to be\nright 80% of the time", ML, "6"),
    (1, R2, "Range is given", "Patient: own time range\nStaff: queue and alerts", PERSON, "7"), (0, R2, "Exam starts", "The true wait\nis now known", PERSON, "8"),
    (0, R4, "Past exams", "130,431 records from\nfour departments", DATA, "a"), (1, R4, "Clean and sort", "Order by arrival, one\nseries per department", DATA, "b"),
    (2, R4, "Build safe features", "Past waits count only if\nthat exam had started", DATA, "c"), (3, R4, "Split by time", "64% to train, 16% to\ncorrect, last 20% to test", DATA, "d"),
    (3, R3, "Tune and train", "XGBoost models, plus a\nforest for the limits", ML, "e"), (2, R3, "Measure the misses", "How far true waits fall\noutside the limits", ML, "f"),
    (1, R3, "Test and explain", "Ablation, error analysis,\nhardest patients, transfer", ML, "g")]:
    box(ax, C[i], y, bw, bh, t, d, k, num=m)
for i in range(3): arrow(ax, [(C[i] + bw, R1 + bh / 2), (C[i + 1], R1 + bh / 2)]); arrow(ax, [(C[i] + bw, R4 + bh / 2), (C[i + 1], R4 + bh / 2)])
arrow(ax, [(M[3], R1), (M[3], R2 + bh)]); arrow(ax, [(M[3], R4 + bh), (M[3], R3)])
for i in (3, 2, 1): arrow(ax, [(C[i], R2 + bh / 2), (C[i - 1] + bw, R2 + bh / 2)])
for i in (3, 2): arrow(ax, [(C[i], R3 + bh / 2), (C[i - 1] + bw, R3 + bh / 2)])
arrow(ax, [(M[0], R2 + bh), (M[0], 99), (M[1], 99), (M[1], R1)]); ax.text(M[1] + 1.8, 98.6, "start time saved, used for later patients", ha="left", va="center", fontsize=6.6, style="italic", color=INK)
arrow(ax, [(M[1] + 6, R2 + bh), (M[1] + 6, 92.5), (M[3] - 8, 92.5), (M[3] - 8, R2 + bh)], color=ML[0]); ax.text((M[1] + M[3]) / 2 - 1, 90.2, "still waiting at a checkpoint: new range", ha="center", va="center", fontsize=6.6, style="italic", color=ML[0])
for i, t in ((3, "trained models"), (2, "correction")):
    arrow(ax, [(M[i], R3 + bh), (M[i], R2)], dash=True, color=ML[0]); ax.text(M[i] + 1.5, 61, t, ha="left", va="center", fontsize=6.6, style="italic", color=ML[0])
for k, (kind, t) in enumerate([(PERSON, "People and events"), (DATA, "Data steps"), (ML, "Machine learning steps")]):
    y = R3 + 13 - k * 5.4; ax.add_patch(Rectangle((C[0], y), 3.6, 3.6, fc=kind[1], ec=kind[0], lw=.9)); ax.text(C[0] + 5.4, y + 1.7, t, ha="left", va="center", fontsize=6.8, color="#222222")
save(fig, 1)

# ======================= Fig 2: workflow =======================
W, H = 174, 133
fig, ax = canvas(W, H)
LW = [35, 54, 37, 36]; G = 3.3; LX = [1]
for w in LW[:-1]: LX.append(LX[-1] + w + G)
top = H - 1
for x, w, t, c in zip(LX, LW, ["1  Data preparation", "2  Known-at-arrival inputs", "3  Models and ranges", "4  Evaluation"], [PERSON, DATA, ML, TEST]):
    ax.add_patch(Rectangle((x, 1), w, top - 1, fc="#fbfbfb", ec="#c4c4c4", lw=.6)); ax.add_patch(Rectangle((x, top - 9), w, 9, fc=c[0], ec=c[0], lw=.6)); ax.text(x + w / 2, top - 4.5, t, ha="center", va="center", fontsize=7.4, fontweight="bold", color="white")
def chain(x, w, items, y0, gap=5.2, kind=DATA):
    ys = []; y = y0
    for t, d, h in items:
        y -= h; box(ax, x, y, w, h, t, d, kind, ts=7, ds=6.2); ys.append((y, h)); 
        y -= gap
    for (ya, ha_), (yb, hb) in zip(ys, ys[1:]): arrow(ax, [(x + w / 2, ya), (x + w / 2, yb + hb)])
    return ys
def link(chain_from, xf, wf, chain_to, xt):
    yb = chain_from[-1][0]; ty, th = chain_to[0]; gx = xt - 2.5 - G / 2
    arrow(ax, [(xf + wf / 2, yb), (xf + wf / 2, yb - 3), (gx, yb - 3), (gx, ty + th / 2), (xt, ty + th / 2)])
Y0 = top - 13; p = 2.5
c1 = chain(LX[0] + p, LW[0] - 2 * p, [("Load four sheets", "MRI, ultrasound,\nCT and X-ray", 13), ("Identify the sheets", "exam types and counts\nshow which is which", 13), ("Sort by arrival time", "one ordered series\nper department", 13), ("Set the target", "minutes after the schedule;\nX-ray: after arrival", 13), ("Audit supplied fields", "rebuild four fields from\nthe timestamps", 13)], Y0, kind=PERSON)
x2, w2m = LX[1] + 2.5, 31; sx = x2 + w2m + 6; sw = LX[1] + LW[1] - 2 - sx
y = Y0 - 12; box(ax, x2, y, w2m, 12, "For each patient i", "in arrival order", ts=7, ds=6.2); f1 = y; d1 = f1 - 13.2
diamond(ax, x2 + w2m / 2, d1, w2m, 16, "Exam j started\nbefore patient i arrived?"); arrow(ax, [(x2 + w2m / 2, f1), (x2 + w2m / 2, d1 + 8)])
box(ax, sx, d1 - 6, sw, 12, "Not known\nyet; left out", "", ("#64748b", "#eef1f5"), ts=6); arrow(ax, [(x2 + w2m, d1), (sx, d1)]); ax.text(x2 + w2m + 3, d1 + 1.4, "No", fontsize=6, style="italic", ha="center", va="bottom")
c2 = chain(x2, w2m, [("Seven past-wait inputs", "last 1\u20133 waits; mean and\nSD of last 5 and 10", 14), ("Supplied queue fields", "queue, delays, scanners,\ncalendar", 13), ("Time to appointment", "scheduled \u2212 arrival time\n(not for X-ray)", 13), ("Input table", "93 inputs; X-ray 64", 11)], d1 - 13.2)
arrow(ax, [(x2 + w2m / 2, d1 - 8), (x2 + w2m / 2, c2[0][0] + c2[0][1])]); ax.text(x2 + w2m / 2 + 1.2, d1 - 10.8, "Yes", fontsize=6, style="italic", ha="left", va="center")
c3 = chain(LX[2] + p, LW[2] - 2 * p, [("Split by time", "64% train, 16% correct,\n20% test", 13), ("Tune", "40 settings for the start\ntime, 15 for the limits", 13), ("Train the limits", "boosted trees and a\nforest, then averaged", 13), ("Correct the range", "each limit on its own,\nfrom later exams", 13), ("Update while waiting", "new range for patients still\nwaiting at a checkpoint", 13), ("Train the late alert", "threshold set to catch\n70% of late patients", 13)], Y0, kind=ML)
c4 = chain(LX[3] + p, LW[3] - 2 * p, [("Accuracy", "against simple rules and\nseven other models", 13), ("Range quality", "coverage, width, and the\nhardest fifth of patients", 13), ("Ablation study", "input groups, training\nand range design", 13), ("Error analysis", "size, direction and place\nof the errors", 13), ("Stability", "five later periods,\ntuned again each time", 13), ("Transfer", "a new department with\nfew local exams", 13)], Y0, kind=TEST)
link(c1, LX[0] + p, LW[0] - 2 * p, [(f1, 12)], x2); link(c2, x2, w2m, c3, LX[2] + p); link(c3, LX[2] + p, LW[2] - 2 * p, c4, LX[3] + p)
save(fig, 2)

def grid(h, cols=4, **k):
    fig, ax = plt.subplots(1, cols, figsize=(174 * MM, h * MM), **k); return fig, ax
def done(fig, n):
    if not ONLY or n in ONLY: fig.savefig(f"{OUT}/Fig{n}.png", dpi=600, facecolor="white")
    plt.close(fig)
# ======================= Fig 3: distribution of waits (test period) =======================
fig, ax = grid(48)
for a, f in zip(ax, FAC):
    y = Q[f]["y"]; lo, hi = (0, 40) if f == "F4" else (-120, 120); a.hist(np.clip(y, lo, hi), bins=np.linspace(lo, hi, 41), weights=np.full(len(y), 100 / len(y)), color=CO, edgecolor="white", linewidth=.3)
    a.axvline(np.median(y), color="#9a1246", lw=1, ls="--"); a.set_title(FAC[f], fontsize=8, fontweight="bold", loc="left"); a.set_xlabel("Minutes from arrival" if f == "F4" else "Minutes from schedule"); a.text(.97, .95, f"median {np.median(y):.0f}", transform=a.transAxes, ha="right", va="top", color="#9a1246")
ax[0].set_ylabel("Share of test exams (%)"); fig.tight_layout(w_pad=1.2); done(fig, 3)
# ======================= Fig 4: accuracy =======================
fig, ax = grid(62); K = [("last known wait", "Last known wait"), ("mean", "Average wait"), ("tree", "Decision tree"), ("LSTM", "LSTM"), ("ridge", "Ridge"), ("forest", "Random forest"), ("catboost", "CatBoost"), ("xgboost", "XGBoost")]
for a, f in zip(ax, FAC):
    m = X(f, "models")["test"]; v = [X(f, "sequence")["LSTM"]["mae"][0] if k == "LSTM" else m[k]["mae"] for k, _ in K]; a.barh(range(8), v, height=.64, color=[CS] * 2 + ["#9cc9bb"] * 5 + [CO]); a.set_yticks(range(8), [t for _, t in K] if a is ax[0] else [""] * 8); a.invert_yaxis(); a.tick_params(axis="y", length=0); a.set_xlim(0, max(v) * 1.24); a.set_title(FAC[f], fontsize=8, fontweight="bold", loc="left"); a.set_xlabel("Mean absolute error (min)")
    for i, x in enumerate(v): a.text(x + max(v) * .02, i, f"{x:.1f}", va="center", fontsize=6.5)
fig.tight_layout(w_pad=.8); done(fig, 4)
# ======================= Fig 5: coverage by fifth =======================
fig, ax = grid(56, sharey=True)
for a, f in zip(ax, FAC):
    g = "predicted wait" if f == "F4" else "schedule gap"; a.axhline(80, color="#222222", lw=.8, ls=(0, (4, 3)))
    for k, c, m, l in (("Single width", CS, "s", "Single width"), ("Average of both + separate correction of each limit", CO, "o", "Combined range")): a.plot(range(1, 6), [100 * x for x in X(f, "ranges")["test"][k]["fifths"]], color=c, marker=m, ms=4.5, lw=1.6, label=l)
    a.set_title(FAC[f], fontsize=8, fontweight="bold", loc="left"); a.set_xticks(range(1, 6)); a.set_xlabel("Fifth by predicted wait" if f == "F4" else "Fifth by time to appointment"); a.set_ylim(40, 100); a.grid(axis="y", color="#e6e6e6", lw=.5); a.set_axisbelow(True)
ax[0].set_ylabel("Waits inside the range (%)"); fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=7.5); fig.tight_layout(rect=(0, 0, 1, .92), w_pad=1); done(fig, 5)
# ======================= Fig 6: updating the range while the patient waits =======================
fig, ax = plt.subplots(2, 4, figsize=(174 * MM, 88 * MM)); UP = "updated, waiting time and queue"
for j, f in enumerate(FAC):
    w = X(f, "cwaiting"); t = list(w)
    for i, (m, k, top) in enumerate((("coverage", 100, 100), ("mae", 1, None))):
        a = ax[i, j]; u, v = [w[c]["arrival range"][m] * k for c in t], [w[c][UP][m] * k for c in t]
        for d, z, c, l in ((-.19, u, CS, "Range or prediction set at arrival"), (.19, v, CO, "Updated while waiting")):
            a.bar(np.arange(3) + d, z, .35, color=c, label=l)
            for x, y in enumerate(z): a.text(x + d, y + (1.5 if i == 0 else max(u) * .02), f"{y:.0f}" if i == 0 else f"{y:.1f}", ha="center", va="bottom", fontsize=6, bbox=dict(facecolor="white", edgecolor="none", pad=.4) if i == 0 else None)
        a.set_xticks(range(3), t); a.set_ylim(0, top or max(u) * 1.18)
        if i == 0: a.axhline(80, color="#222222", lw=.8, ls=(0, (4, 3)), zorder=0); a.set_title(FAC[f], fontsize=8, fontweight="bold", loc="left")
        else: a.set_xlabel("Minutes after arrival" if f == "F4" else "Minutes after schedule")
ax[0, 0].set_ylabel("Waits inside the range (%)"); ax[1, 0].set_ylabel("Mean absolute error (min)"); fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=7.5); fig.tight_layout(rect=(0, 0, 1, .945), w_pad=1, h_pad=1.2); done(fig, 6)
# ======================= Fig 7: ablation of input groups =======================
G = ["Time to appointment", "Recent waits and delays", "Queue", "Rooms and exams in progress", "Coming schedule", "Exam mix", "Calendar and clock"]; fig, ax = plt.subplots(2, 4, figsize=(174 * MM, 92 * MM), sharey=True)
for j, f in enumerate(FAC):
    d = X(f, "inputs")
    for i, (m, l) in enumerate((("drop_mae", "Added error (min)"), ("drop_score", "Added interval score"))):
        a = ax[i, j]; a.axvline(0, color="#222222", lw=.7)
        for y, g in enumerate(G):
            if g in d: v = d[g][m]; sig = v[1] > 0; a.plot(v[1:], [y, y], color=CO if sig else CS, lw=1.6, solid_capstyle="butt"); a.plot(v[0], y, "o" if sig else "s", color=CO if sig else CS, ms=4.2)
            else: a.text(.5, y, "not recorded", transform=a.get_yaxis_transform(), ha="center", va="center", fontsize=6, color="#777777")
        a.set_yticks(range(7), G); a.set_ylim(6.6, -.6); a.tick_params(axis="y", length=0); a.set_xlabel(l); a.grid(axis="x", color="#e6e6e6", lw=.5); a.set_axisbelow(True)
        if i == 0: a.set_title(FAC[f], fontsize=8, fontweight="bold", loc="left")
fig.tight_layout(w_pad=.8, h_pad=1.2); done(fig, 7)
# ======================= Fig 8: error analysis =======================
fig, ax = plt.subplots(2, 4, figsize=(174 * MM, 92 * MM))
for j, f in enumerate(FAC):
    e = X(f, "errors"); lo, hi = {"F2": (-80, 100), "F1": (-60, 70), "F3": (-140, 120), "F4": (0, 45)}[f]; a = ax[0, j]; y, p = np.clip(Q[f]["y"], lo, hi), np.clip(Q[f]["point"], lo, hi)
    a.hexbin(y, p, gridsize=32, extent=(lo, hi, lo, hi), bins="log", mincnt=1, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("g", ["#d7ebe4", CO, "#06281f"]), linewidths=.1); a.plot([lo, hi], [lo, hi], color="#9a1246", lw=1, ls="--"); a.set_xlim(lo, hi); a.set_ylim(lo, hi); a.set_aspect("equal"); a.set_title(FAC[f], fontsize=8, fontweight="bold", loc="left"); a.set_xlabel("Actual wait (min)")
    a = ax[1, j]; b = [z["bias"] for z in e["decile"]]; a.bar(range(1, 11), b, .7, color=[CO if v > 0 else "#9a1246" for v in b]); a.plot(range(1, 11), [z["mae"] for z in e["decile"]], color="#222222", marker="o", ms=3, lw=1); a.axhline(0, color="#222222", lw=.7); a.set_xticks([1, 4, 7, 10]); a.set_xlabel("Tenth by actual wait")
ax[0, 0].set_ylabel("Predicted wait (min)"); ax[1, 0].set_ylabel("Error (min)"); fig.legend(handles=[Line2D([], [], color="#222222", marker="o", ms=3, lw=1, label="Mean absolute error"), Rectangle((0, 0), 1, 1, color=CO, label="Bias, predicted too late"), Rectangle((0, 0), 1, 1, color="#9a1246", label="Bias, predicted too early")], loc="lower center", ncol=3, frameon=False, fontsize=7); fig.tight_layout(rect=(0, .05, 1, 1), w_pad=.8, h_pad=1.2); done(fig, 8)
# ======================= Fig 9: stability =======================
fig, ax = grid(52, sharey=True)
for a, f in zip(ax, FAC):
    w = X(f, "cstability")["periods"]; a.axhline(80, color="#222222", lw=.8, ls=(0, (4, 3)))
    for k, c, m, l in (("single", CS, "s", "Single width"), ("combined", CO, "o", "Combined range")): a.plot(range(1, 6), [100 * x[k]["coverage"] for x in w], color=c, marker=m, ms=4.5, lw=1.6, label=l)
    a.set_title(FAC[f], fontsize=8, fontweight="bold", loc="left"); a.set_xticks(range(1, 6)); a.set_xlabel("Later period"); a.set_ylim(60, 100); a.grid(axis="y", color="#e6e6e6", lw=.5); a.set_axisbelow(True)
ax[0].set_ylabel("Waits inside the range (%)"); fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=7.5); fig.tight_layout(rect=(0, 0, 1, .91), w_pad=1); done(fig, 9)
# ======================= Fig 10: SHAP =======================
fig, ax = plt.subplots(2, 2, figsize=(174 * MM, 92 * MM))
for a, f in zip(ax.ravel(), FAC):
    t = S[f]["shap"][:7]; a.barh(range(7), [x[2] * 100 for x in t], height=.62, color=CO); a.set_yticks(range(7), [x[0] for x in t], fontsize=6.5); a.invert_yaxis(); a.tick_params(axis="y", length=0); a.set_title(FAC[f], fontsize=8, fontweight="bold", loc="left"); a.set_xlabel("Share of total mean |SHAP| (%)"); a.set_xlim(0, t[0][2] * 118)
    for i, x in enumerate(t): a.text(x[2] * 100 + t[0][2] * 2, i, f"{x[2] * 100:.0f}", va="center", fontsize=6.5)
fig.tight_layout(w_pad=1.5, h_pad=1.5); done(fig, 10)
# ======================= Fig 11: effect of the leading input =======================
fig, ax = grid(50)
for a, f in zip(ax, FAC):
    d = X(f, "errors")["dependence"]; x, v = np.array(d["x"]), np.array(d["shap"]); l, h = np.quantile(x, [.01, .99]); k = (x >= l) & (x <= h); a.axhline(0, color="#222222", lw=.7); a.scatter(x[k], v[k], s=3, color=CO, alpha=.35, lw=0); a.set_title(FAC[f], fontsize=8, fontweight="bold", loc="left"); a.set_xlabel("Summed delay of patients\nwaiting, by exam code" if f == "F4" else "Minutes to appointment")
ax[0].set_ylabel("Effect on predicted wait (min)"); fig.tight_layout(w_pad=1); done(fig, 11)
# ======================= Fig 12: transfer =======================
fig, ax = grid(56, 3)
for a, f in zip(ax, ("F2", "F1", "F3")):
    t = X(f, "transfer")["curve"]; x = [u["k"] for u in t]
    for k, c, m, l in (("local", CS, "s", "Local exams only"), ("pooled", CO, "o", "Local exams plus the other two departments")):
        a.plot(x, [u[k][0] for u in t], color=c, marker=m, ms=4.5, lw=1.6, label=l); a.fill_between(x, [u[k][1] for u in t], [u[k][2] for u in t], color=c, alpha=.15, lw=0)
    a.axhline(R[f]["mae"]["xgboost"], color="#222222", lw=.8, ls=(0, (4, 3))); a.set_xscale("log"); a.set_xticks(x, [f"{u:,}" for u in x]); a.minorticks_off(); a.set_title(FAC[f], fontsize=8, fontweight="bold", loc="left"); a.set_xlabel("Local exams available")
ax[0].set_ylabel("Mean absolute error (min)"); fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=7.5); fig.tight_layout(rect=(0, 0, 1, .92), w_pad=1.2); done(fig, 12)
print("figures saved")
