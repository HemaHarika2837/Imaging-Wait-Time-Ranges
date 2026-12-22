"""Combined range: the average of the limits of a boosted quantile model and of a quantile regression forest,
with each limit corrected on its own. Used by the app and by 7_build_update_models.py."""
import numpy as np

def pack_forest(rf, X, y):
    """Keeps, for every tree, the training waits sorted by leaf, so that limits can be read without the training inputs."""
    L = rf.apply(X); vals, start, size = [], [], []
    for j, e in enumerate(rf.estimators_):
        o = np.argsort(L[:, j], kind="stable"); cnt = np.bincount(L[:, j], minlength=e.tree_.node_count); vals.append(y[o].astype("float32")); size.append(cnt.astype("int32")); start.append((np.cumsum(cnt) - cnt).astype("int32"))
    return dict(rf=rf, vals=vals, start=start, size=size)

def forest_limits(F, X, al=(.1, .9)):
    T = F["rf"].apply(X); out = np.empty((len(X), len(al)))
    for i, row in enumerate(T):
        v = [F["vals"][j][F["start"][j][k]:F["start"][j][k] + F["size"][j][k]] for j, k in enumerate(row)]
        w = np.concatenate([np.full(len(k), 1 / len(k)) for k in v]); v = np.concatenate(v); o = np.argsort(v); cw = np.cumsum(w[o]) / w.sum()
        out[i] = v[o][np.minimum(np.searchsorted(cw, al), len(v) - 1)]
    return out

def limits(m, Z, floor=None):
    """Corrected lower and upper limit for each row. floor: minutes already waited, for updated ranges."""
    H = (np.sort(m["quant"].predict(Z), 1) + forest_limits(m["forest"], np.nan_to_num(Z))) / 2
    if floor is not None: H = np.maximum(H, floor)
    lo, hi = H[:, 0] - m["low"], H[:, 1] + m["high"]
    return (lo, hi) if floor is None else (np.maximum(lo, floor), np.maximum(hi, floor))
