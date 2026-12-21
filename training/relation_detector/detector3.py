"""Detector stage: calibration per group at mission level.
Builds on detector.py / detector2.py (unchanged). All parameters follow general rules on NORMAL data only.
Per group g the mission maximum M_g = max_t s_{t,g} of the calibration half A of normal val is the reference; a window
score s is mapped to p_g(s) = P_normal(M_g >= s) (survival of the mission maxima), then Bonferroni over the groups
z_t = -log10(G min_g p_g) as before. Mission statistic max_t z_t, threshold h on half B for 5 % false alarms per
mission, alarms and detection rules as detector2.run (max).
Calibration of the mission maxima:
  "memp":  empirical p-value (resolution floor 1/(n_A + 1))
  "mgpd0": empirical in the body, generalized Pareto tail above the Q_TAIL quantile of the mission maxima
           (probability-weighted moments, xi < 0 replaced by the exponential tail as gpd0); p floored at 1e-15;
           a group with fewer than 50 exceedances stays empirical"""
import numpy as np
import detector as D
import detector2 as D2

Q_TAIL = 0.6          # tail above the 60th percentile: >= 50 exceedances for n_A >= 125 (gpd fit needs >= 50)


def mission_max(missions, keys, X):
    return np.stack([X(missions[k]).max(0) for k in keys])


def calibrator(calM, calib):
    if calib == "memp": return D.Calibrator(calM)
    if calib == "mgpd0": return D2.CalibratorGPD(calM, q=Q_TAIL, xi_min=0.0)
    raise ValueError(calib)


def run(missions, fam, cols=None, calib="mgpd0", target=0.05, reach=16.0, types=(), flag=(), drop_flag=False):
    """flag: keys of normal missions considered separately (Befund 20); false alarm on them reported as fa_flag over
    val half B and test. drop_flag: leave them out of calibration (half A), threshold (half B) and fa_val / fa_test.
    The halves are formed on all val missions before leaving out, so A and B stay the same otherwise."""
    X = lambda d: d[fam] if cols is None else d[fam][:, cols]
    val = [k for k, d in missions.items() if d["split"] == "val"]; A, B = D.split_val(val); flag = set(flag)
    out = (lambda k: k in flag) if drop_flag else (lambda k: False)
    A = [k for k in A if not out(k)]; B = [k for k in B if not out(k)]
    calM = mission_max(missions, A, X); cal = calibrator(calM, calib); G = calM.shape[1]
    # groups with fewer than 50 exceedances (ties of discrete scores) keep the empirical p-value, as gpd in detector2
    n_exc = [int((calM[:, g] > t[0]).sum()) for g, t in enumerate(cal.tail)] if calib == "mgpd0" else None
    Z = {m: D.combine(cal.pvals(X(d))) for m, d in missions.items()}
    floor = 1 / (cal.n + 1) if calib == "memp" else D2.P_FLOOR
    res = {"calib": calib, "groups": G, "n_cal_missions": len(A), "z_cap": float(-np.log10(G * floor)),
           "gpd_xi": [t[2] for t in cal.tail] if calib == "mgpd0" else None, "n_exc": n_exc,
           "tail_groups": [bool(np.isfinite(t[3])) for t in cal.tail] if calib == "mgpd0" else None}
    stat = lambda m: Z[m].max()
    h = float(np.quantile([stat(k) for k in B], 1 - target)); r = {"h": h}
    for sp in ("val", "test", "ekf3", "ekf3_t10"):
        ks = [k for k, d in missions.items() if d["split"] == sp and (sp != "val" or k in B) and not out(k)]
        if ks: r[f"fa_{sp}"] = float(np.mean([stat(k) > h for k in ks])); r[f"n_{sp}"] = len(ks)
    Bf = set(D.split_val(val)[1])
    kf = [k for k in flag if k in missions and (missions[k]["split"] == "test" or k in Bf)]
    if flag: r["fa_flag"] = float(np.mean([stat(k) > h for k in kf])) if kf else None; r["n_flag"] = len(kf)
    hours, n_al = 0.0, 0
    for k, d in missions.items():
        if d["split"] != "test" or out(k): continue
        n_al += len(D2._max_alarms(Z[k], h)); hours += (d["t_end"][-1] - d["t_end"][0]) / 3600
    r["alarms_per_h_test"] = n_al / max(hours, 1e-9)
    # false alarms on normal test by mission length (tercile), check of the length dependence of the maximum
    te = [k for k, d in missions.items() if d["split"] == "test" and not out(k)]; ln = np.array([len(missions[k]["t_end"]) for k in te])
    q = np.quantile(ln, [1 / 3, 2 / 3]); fa = np.array([stat(k) > h for k in te])
    r["fa_test_by_length"] = {f"le{int(q[0])}": float(fa[ln <= q[0]].mean()),
                              f"mid": float(fa[(ln > q[0]) & (ln <= q[1])].mean()), f"gt{int(q[1])}": float(fa[ln > q[1]].mean())}
    r["test_flights"] = [[int(a), bool(b)] for a, b in zip(ln, fa)]                 # for the trend test (trend.py)
    for typ in types:
        ks = [k for k, d in missions.items() if d["split"] == typ]; det_, strict, pre, dl = [], [], [], []
        for k in ks:
            d = missions[k]; al = D2._max_alarms(Z[k], h); t = d["t_end"]; ta = t[al] if len(al) else np.zeros(0)
            rr = 0.0 if typ == "gnss_spoofing" else reach
            hit = ta[(ta >= d["a0"]) & (ta <= d["a1"] + rr)]
            det_.append(len(hit) > 0); strict.append(bool(np.any((ta >= d["a0"]) & (ta <= d["a1"]))))
            pre.append(bool(np.any(ta < d["a0"])))
            if len(hit): dl.append(hit[0] - d["a0"])
        r[typ] = {"n": len(ks), "det": float(np.mean(det_)) if ks else None, "strict": float(np.mean(strict)) if ks else None,
                  "pre": float(np.mean(pre)) if ks else None, "delay_med": float(np.median(dl)) if dl else None}
    res["max"] = r
    return res
