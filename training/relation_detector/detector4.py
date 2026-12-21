"""Detector stage with start rule S-A and length correction L-A. Builds on detector3.py (unchanged); same halves, threshold and detection rules.
S-A (start): only windows whose start (t_end - (L-1)/f) lies at least START_S after the on-board take-off (first step
  with relative_alt >= 10 m, takeoff_times.py; AUTO follows 2.6-6.8 s later) are scored, for normal and disturbed
  missions alike. Missions without a take-off time keep the old start (t_end >= 30 s).
L-A (length): window-level calibration instead of the mission maximum: per group a generalized Pareto tail above the
  Q_W quantile of all scored windows of half A (gpd0 rule of detector2, p floored at 1e-15); window p-value
  p_w = min(1, G min_g p_g) (Bonferroni over groups, as before); Sidak over the effective number of windows of the
  mission, p'_w = 1 - (1 - p_w)^(n / tau), with n the number of scored windows of the mission and tau the integrated
  autocorrelation time of the window z (= -log10 p_w), estimated on half A (mean autocorrelation over the missions,
  summed up to the first lag below 0.05, at most 64 lags). Window statistic z'_w = -log10 p'_w; the mission statistic
  is max_w z'_w and the threshold h is the 95 % quantile on half B as before. Under independence of the effective windows
  this gives the same false-alarm probability for every mission length.
L-A2 (length, empirical exponent): window p-values as in L-A, but the
  number of effective windows is not n / tau. Mission minimum p_min = min_w p_w is modelled as
  P(p_min <= x) = 1 - (1 - x)^m(n) with m(n) = exp(alpha) n^beta; alpha, beta by maximum likelihood on the scored
  missions of half A (beta = 1 with exp(alpha) = 1 / tau is L-A, beta = 0 is no length effect). Window statistic
  z'_w = -log10(1 - (1 - p_w)^m(n)); mission statistic, threshold h and rules as in L-A.
All parameters fixed before any result of this file (L-A2 fixed after the L-A result, before any L-A2 result)."""
import numpy as np
import detector as D
import detector2 as D2
import detector3 as D3

START_S, Q_W, MAX_W = 20.0, 0.99, 400000


def cut_start(missions, takeoff, L_s, start_s=START_S):
    """Copy of missions with the windows before take-off + start_s (window start) removed in every *_g family."""
    out = {}
    for k, d in missions.items():
        mid = k.split(":", 1)[1]; t0 = takeoff.get(mid)
        keep = d["t_end"] - L_s >= t0 + start_s if t0 is not None else d["t_end"] >= 30.0
        if keep.all(): out[k] = d; continue
        if not keep.any(): continue
        out[k] = {f: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for f, v in d.items()}
    return out


def tau_of(Zs, max_lag=64, stop=0.05):
    """Integrated autocorrelation time of the window series in Zs (list of 1-d arrays)."""
    num = np.zeros(max_lag + 1); den = np.zeros(max_lag + 1)
    for z in Zs:
        z = z - z.mean(); v = (z * z).mean()
        if len(z) < 8 or v <= 0: continue
        for k in range(min(max_lag, len(z) - 1) + 1):
            num[k] += (z[:len(z) - k] * z[k:]).mean() / v; den[k] += 1
    rho = num / np.maximum(den, 1); t = 1.0
    for k in range(1, max_lag + 1):
        if den[k] == 0 or rho[k] < stop: break
        t += 2 * rho[k]
    return float(t), [float(r) for r in rho[:9]]


def fit_exponent(pmin, n, betas=np.arange(-1.0, 2.0005, 0.001)):
    """Maximum likelihood of (alpha, beta) for P(p_min <= x) = 1 - (1 - x)^(exp(alpha) n^beta). Profile likelihood:
    for fixed beta the maximum over a = exp(alpha) is a = -N / sum(n^beta log(1 - x)); beta on a grid of 0.001."""
    x = np.clip(np.asarray(pmin, np.float64), 1e-300, 1 - 1e-12); ln = np.log(np.asarray(n, np.float64)); l1 = np.log1p(-x)
    N = len(x); best = (-np.inf, 0.0, 0.0)
    for b in betas:
        nb = np.exp(b * ln); a = -N / np.sum(nb * l1)
        ll = N * np.log(a) + b * ln.sum() + np.sum((a * nb - 1) * l1)
        if ll > best[0]: best = (ll, float(np.log(a)), float(b))
    return best[1], best[2]


def run(missions, fam, takeoff=None, L_s=15.75, length="sidak", target=0.05, reach=16.0, types=(), flag=(), drop_flag=False,
        seed=0):
    """As detector3.run; takeoff: dict mission_id -> take-off time [s] (S-A, None = old start); length "sidak" (L-A), "emp" (L-A2) or
    "mission" (detector3 calibration on the cut windows)."""
    M = cut_start(missions, takeoff, L_s) if takeoff is not None else missions
    if length == "mission":
        r = D3.run(M, fam, calib="mgpd0", target=target, reach=reach, types=types, flag=flag, drop_flag=drop_flag)
        r["start"] = "S-A" if takeoff is not None else "30 s"; return r
    X = lambda d: d[fam]
    val = [k for k, d in M.items() if d["split"] == "val"]; A, B = D.split_val(val); flag = set(flag)
    out = (lambda k: k in flag) if drop_flag else (lambda k: False)
    A = [k for k in A if not out(k)]; B = [k for k in B if not out(k)]
    W = np.concatenate([X(M[k]) for k in A]).astype(np.float64)
    if len(W) > MAX_W: W = W[np.random.default_rng(seed).choice(len(W), MAX_W, replace=False)]
    cal = D2.CalibratorGPD(W, q=Q_W, xi_min=0.0); G = W.shape[1]
    zw = {k: D.combine(cal.pvals(X(d))) for k, d in M.items()}                       # -log10 min(1, G min p)
    tau, rho = tau_of([zw[k] for k in A])
    if length == "emp":
        alpha, beta = fit_exponent([10.0 ** (-zw[k].max()) for k in A], [len(zw[k]) for k in A])
        meff = lambda n: np.exp(alpha) * n ** beta
    else:
        alpha = beta = None; meff = lambda n: n / tau

    def zs(z):                                                                       # Sidak over m(n) windows
        p = np.clip(10.0 ** (-z), 1e-300, 1.0); m = meff(len(z))
        pm = -np.expm1(m * np.log1p(-np.minimum(p, 1 - 1e-16)))
        return -np.log10(np.clip(pm, 1e-300, 1.0))
    Z = {k: zs(z) for k, z in zw.items()}
    res = {"calib": "window gpd0 + sidak" + (" empirical exponent" if length == "emp" else ""),
           "start": "S-A" if takeoff is not None else "30 s", "groups": G, "tau": tau, "rho": rho, "alpha": alpha, "beta": beta, "n_cal_windows": int(len(W)), "n_cal_missions": len(A)}
    stat = lambda m: Z[m].max()
    h = float(np.quantile([stat(k) for k in B], 1 - target)); r = {"h": h}
    for sp in ("val", "test"):
        ks = [k for k, d in M.items() if d["split"] == sp and (sp != "val" or k in B) and not out(k)]
        if ks: r[f"fa_{sp}"] = float(np.mean([stat(k) > h for k in ks])); r[f"n_{sp}"] = len(ks)
    Bf = set(D.split_val(val)[1])
    kf = [k for k in flag if k in M and (M[k]["split"] == "test" or k in Bf)]
    if flag: r["fa_flag"] = float(np.mean([stat(k) > h for k in kf])) if kf else None; r["n_flag"] = len(kf)
    te = [k for k, d in M.items() if d["split"] == "test" and not out(k)]; ln = np.array([len(M[k]["t_end"]) for k in te])
    q = np.quantile(ln, [1 / 3, 2 / 3]); fa = np.array([stat(k) > h for k in te])
    r["fa_test_by_length"] = {f"le{int(q[0])}": float(fa[ln <= q[0]].mean()), "mid": float(fa[(ln > q[0]) & (ln <= q[1])].mean()),
                              f"gt{int(q[1])}": float(fa[ln > q[1]].mean())}
    r["test_flights"] = [[int(a), bool(b)] for a, b in zip(ln, fa)]                 # for the trend test (trend.py)
    for typ in types:
        ks = [k for k, d in M.items() if d["split"] == typ]; strict = []
        for k in ks:
            d = M[k]; al = D2._max_alarms(Z[k], h); ta = d["t_end"][al] if len(al) else np.zeros(0)
            strict.append(bool(np.any((ta >= d["a0"]) & (ta <= d["a1"]))))
        r[typ] = {"n": len(ks), "strict": float(np.mean(strict)) if ks else None}
    res["max"] = r
    return res
