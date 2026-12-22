"""Saves the held-out test exams (last 20%) for the app's replay. Usage: 3_build_app_data.py <folder with F1.pkl ... F4.pkl>"""
import sys, joblib, numpy as np
for f in ("F1", "F2", "F3", "F4"):
    D = joblib.load(f"{sys.argv[1]}/{f}.pkl"); n = D["n"]
    joblib.dump(dict(Z=np.column_stack([D["X"], D["safe"]]).astype("float32")[n:], y=D["y"][n:], A=D["A"][n:], gap=D["mts"][n:], cols=D["cols"]), f"app/{f}_test.pkl", compress=3)
    print(f, len(D["y"]) - n)
