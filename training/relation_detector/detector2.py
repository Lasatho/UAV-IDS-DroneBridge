"""Stage 2 variants.
Builds on detector.py (unchanged). All parameters follow general rules on NORMAL data only.
Calibration per group:
  "emp": empirical p-value as detector.Calibrator (resolution floor 1/(n+1))
  "gpd": empirical p-value in the body, generalized Pareto tail above the 99th percentile of the calibration windows
         (probability-weighted moments, Hosking & Wallis 1987); p floored at 1e-15
  "gpd0": as "gpd", but a tail without a finite upper end point (xi >= 0): if the fit gives xi < 0, the exponential
         tail (xi = 0, sigma = mean excess) is used instead (2026-11-25, after the result that xi < 0 assigns p = 0 to
         values beyond the fitted end point, also in normal flights)
Detectors (combination over groups, threshold h, false alarms and attack rules as detector.run):
  "max":      Bonferroni z, mission statistic max_t z_t, all windows (as detector.run)
  "cusum8":   CUSUM per group on u = Phi^-1(1 - p), k = 0.5, only every `sub`-th window (non-overlapping, sub = window
              length / step = 8); reference for the overlap effect
  "cusum_ss" (1a, mission baseline): u'_t = (u_t - m_t) / s_g with the shrunken running mean of the same mission
              m_t = sum_{s<t} u_s / (n_t + lam_g) (empirical Bayes, lam_g = within / between mission variance of u_g on
              the calibration half; between variance <= 0 -> no baseline), s_g = within-mission sd of u_g; k = 0.5;
              every `sub`-th window
  "cusum_kq" (1b): k_g = 95th percentile of the mission means of u_g on the calibration half; every `sub`-th window"""
import numpy as np
import detector as D

P_FLOOR = 1e-15


def gpd_pwm(y):
    """Generalized Pareto fit (xi, sigma) to exceedances y > 0 by probability-weighted moments (Hosking & Wallis 1987).
    Survival (1 + xi y / sigma)^(-1/xi)."""
    y = np.sort(np.asarray(y, np.float64)); m = len(y); pp = (np.arange(1, m + 1) - 0.35) / m
    a0 = y.mean(); a1 = np.mean((1 - pp) * y); den = a0 - 2 * a1
    return 2 - a0 / den, 2 * a0 * a1 / den


def gpd_sf(y, xi, sig):
    y = np.maximum(y, 0.0)
    if abs(xi) < 1e-6: return np.exp(-y / sig)
    b = 1 + xi * y / sig
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, np.power(np.maximum(b, 1e-300), -1 / xi), 0.0)


class CalibratorGPD(D.Calibrator):
    def __init__(self, cal, q=0.99, xi_min=None):
        super().__init__(cal); self.tail = []
        for g in range(cal.shape[1]):
            x = cal[:, g].astype(np.float64); u0 = np.quantile(x, q); y = x[x > u0] - u0
            fit = gpd_pwm(y) if len(y) >= 50 and y.std() > 0 else (0.0, np.inf)
            if xi_min is not None and np.isfinite(fit[1]) and fit[0] < xi_min: fit = (0.0, float(y.mean()))
            self.tail.append((u0, len(y) / len(x)) + fit)
    def pvals(self, X):
        P = super().pvals(X)
        for g, (u0, zeta, xi, sig) in enumerate(self.tail):
            m = X[:, g] > u0
            if m.any() and np.isfinite(sig): P[m, g] = zeta * gpd_sf(X[m, g] - u0, xi, sig)
        return np.maximum(P, P_FLOOR)


def to_u(P):
    return D.ndtri(np.clip(1 - P, P_FLOOR, 1 - P_FLOOR))


def cusum_k(U, kv, h=None):
    """CUSUM per group with reference value kv (G,). Returns (max over groups of S per step, alarms with reset)."""
    n, G = U.shape; S = np.zeros(G); Sr = np.zeros(G); out = np.zeros(n); al = []
    for i in range(n):
        S = np.maximum(0.0, S + U[i] - kv); out[i] = S.max()
        if h is not None:
            Sr = np.maximum(0.0, Sr + U[i] - kv)
            if Sr.max() > h: al.append(i); Sr[:] = 0.0
    return out, np.array(al, dtype=int)


def baseline(U, lam, s):
    """u'_t = (u_t - m_t) / s with m_t = sum_{s<t} u_s / (n_t + lam) per group (lam inf -> m = 0)."""
    cs = np.vstack([np.zeros((1, U.shape[1])), np.cumsum(U, 0)[:-1]]); n = np.arange(U.shape[0])[:, None]
    m = np.where(np.isfinite(lam), cs / (n + np.where(np.isfinite(lam), lam, 1.0)), 0.0)
    return (U - m) / s


def mission_stats(Us):
    """Us: list of (n_i, G) arrays of one split. Returns lam (G,), within sd (G,), 95th pct of mission means (G,)."""
    means = np.stack([u.mean(0) for u in Us]); ns = np.array([len(u) for u in Us], np.float64)
    wv = np.stack([u.var(0, ddof=1) for u in Us]); sw2 = np.average(wv, 0, weights=ns - 1)
    sb2 = means.var(0, ddof=1) - np.mean(sw2[None, :] / ns[:, None], 0)
    lam = np.where(sb2 > 0, sw2 / np.where(sb2 > 0, sb2, 1.0), np.inf)
    return lam, np.sqrt(sw2), np.quantile(means, 0.95, axis=0)


def run(missions, fam, cols=None, calib="emp", target=0.05, sub=8, reach=16.0, types=(), dets=None):
    X = lambda d: d[fam] if cols is None else d[fam][:, cols]
    val = [k for k, d in missions.items() if d["split"] == "val"]; A, B = D.split_val(val)
    calX = np.concatenate([X(missions[k]) for k in A])
    cal = CalibratorGPD(calX) if calib == "gpd" else CalibratorGPD(calX, xi_min=0.0) if calib == "gpd0" else D.Calibrator(calX)
    PV = {m: cal.pvals(X(d)) for m, d in missions.items()}
    if calib == "emp": PV = {m: np.maximum(p, 0.5 / (cal.n + 1)) for m, p in PV.items()}   # as detector.run (eps)
    Z = {m: D.combine(p) for m, p in PV.items()}
    Us = {m: to_u(p[::sub]) for m, p in PV.items()}; Ts = {m: d["t_end"][::sub] for m, d in missions.items()}
    lam, sw, kq = mission_stats([Us[k] for k in A])
    G = calX.shape[1]; k05 = np.full(G, 0.5)
    ser = {"cusum8": lambda m: (Us[m], k05), "cusum_ss": lambda m: (baseline(Us[m], lam, sw), k05),
           "cusum_kq": lambda m: (Us[m], kq)}
    dets = dets or ["max"] + list(ser)
    cache = {name: {m: f(m) for m in missions} for name, f in ser.items() if name in dets}
    res = {"calib": calib, "groups": G, "lam": lam.tolist(), "sw": sw.tolist(), "kq": kq.tolist(),
           "gpd_xi": [t[2] for t in cal.tail] if calib != "emp" else None,
           "z_cap": float(-np.log10(G * (0.5 / (cal.n + 1) if calib == "emp" else P_FLOOR)))}
    for det in dets:
        if det == "max":
            stat = lambda m: Z[m].max(); alarms = lambda m, h: _max_alarms(Z[m], h); tt = lambda m: missions[m]["t_end"]
        else:
            C = cache[det]; stat = lambda m, C=C: cusum_k(*C[m])[0].max()
            alarms = lambda m, h, C=C: cusum_k(C[m][0], C[m][1], h)[1]; tt = lambda m: Ts[m]
        h = float(np.quantile([stat(k) for k in B], 1 - target)); r = {"h": h}
        for sp in ("val", "test", "ekf3", "ekf3_t10"):
            ks = [k for k, d in missions.items() if d["split"] == sp and (sp != "val" or k in B)]
            if ks: r[f"fa_{sp}"] = float(np.mean([stat(k) > h for k in ks])); r[f"n_{sp}"] = len(ks)
        hours, n_al = 0.0, 0
        for k, d in missions.items():
            if d["split"] != "test": continue
            n_al += len(alarms(k, h)); hours += (d["t_end"][-1] - d["t_end"][0]) / 3600
        r["alarms_per_h_test"] = n_al / max(hours, 1e-9)
        for typ in types:
            ks = [k for k, d in missions.items() if d["split"] == typ]; det_, strict, pre, dl = [], [], [], []
            for k in ks:
                d = missions[k]; al = alarms(k, h); t = tt(k); ta = t[al] if len(al) else np.zeros(0)
                rr = 0.0 if typ == "gnss_spoofing" else reach
                hit = ta[(ta >= d["a0"]) & (ta <= d["a1"] + rr)]
                det_.append(len(hit) > 0); strict.append(bool(np.any((ta >= d["a0"]) & (ta <= d["a1"]))))
                pre.append(bool(np.any(ta < d["a0"])))
                if len(hit): dl.append(hit[0] - d["a0"])
            r[typ] = {"n": len(ks), "det": float(np.mean(det_)) if ks else None, "strict": float(np.mean(strict)) if ks else None,
                      "pre": float(np.mean(pre)) if ks else None, "delay_med": float(np.median(dl)) if dl else None}
        res[det] = r
    return res


def _max_alarms(z, h):
    al = np.where(z > h)[0]
    return al[np.r_[True, np.diff(al) > 1]] if len(al) else al
