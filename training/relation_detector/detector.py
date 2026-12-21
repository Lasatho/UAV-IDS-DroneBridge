"""Stage 2 of the common detector: from per-window group scores to mission-level alarms (numpy only).
Same pipeline for every source (RSSM, MTS-JEPA, raw channels); all parameters fixed by general rules on NORMAL data:
  1. calibration per group: empirical p-value p_g = (1 + #{cal >= s}) / (n_cal + 1) against the windows of the
     calibration half of the normal val missions (removes the heavy-tail dominance of single groups)
  2. combination over groups: Bonferroni, p = min(1, G * min_g p_g) (valid under any dependence); z = -log10 p
  3a. "max" detector: mission statistic = max_t z_t (today's protocol, but on calibrated, combined scores)
  3b. "cusum" detector: one CUSUM per group on normal scores u_g = Phi^-1(1 - p_g) (N(0,1) under the null):
      S_g,t = max(0, S_g,t-1 + u_g,t - k), k = 0.5 (textbook reference value for a shift of one standard deviation);
      mission statistic = max_g max_t S_g,t, alarm when any group exceeds the common h. A CUSUM on the combined
      Bonferroni value does not accumulate a moderate shift in a single group (tested, see test_detector.py).
  4. threshold h = (1 - target) quantile of the mission statistics on the threshold half of normal val
     (target 5 % false alarms per mission); false alarms measured on normal test
  5. operation with reset after an alarm (S = 0) for alarm counts per flight hour and for attack missions.
Attack rules (window end time t): detection = alarm with t in [a0, a1 + reach], reach = window length for all types
except gnss_spoofing (reach 0, the reset jump after the attack is excluded); strict = alarm with t in [a0, a1];
pre-alarm = alarm with t < a0 (from 30 s on); delay = first alarm in the detection interval - a0."""
import numpy as np


class Calibrator:
    def __init__(self, cal):                       # cal (n, G)
        self.s = [np.sort(cal[:, g]) for g in range(cal.shape[1])]; self.n = cal.shape[0]
    def pvals(self, X):                            # X (m, G) -> (m, G)
        return np.stack([(1 + self.n - np.searchsorted(s, X[:, g], side="left")) / (self.n + 1) for g, s in enumerate(self.s)], 1)


def ndtri(p):
    """Inverse standard normal CDF (Acklam's rational approximation, |error| < 1.2e-9), numpy only."""
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    p = np.asarray(p, np.float64); x = np.empty_like(p); lo, hi = p < 0.02425, p > 1 - 0.02425; mid = ~(lo | hi)
    q = np.sqrt(-2 * np.log(p[lo])); x[lo] = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p[mid] - 0.5; r = q * q; x[mid] = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
    q = np.sqrt(-2 * np.log(1 - p[hi])); x[hi] = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    return x


def combine(P):
    return -np.log10(np.minimum(1.0, P.shape[1] * P.min(1)))


def cusum(U, k=0.5, h=None):
    """U (n, G) normal scores. Returns (max over groups of S without reset per step, alarm indices with reset of all
    groups at an alarm)."""
    n, G = U.shape; S = np.zeros(G); Sr = np.zeros(G); out = np.zeros(n); al = []
    for i in range(n):
        S = np.maximum(0.0, S + U[i] - k); out[i] = S.max()
        if h is not None:
            Sr = np.maximum(0.0, Sr + U[i] - k)
            if Sr.max() > h: al.append(i); Sr[:] = 0.0
    return out, np.array(al, dtype=int)


def split_val(keys, seed=0):
    k = sorted(keys); p = np.random.default_rng(seed).permutation(len(k)); half = len(k) // 2
    return [k[i] for i in p[:half]], [k[i] for i in p[half:]]


def run(missions, fam, cols=None, target=0.05, k=0.5, reach=16.0, types=()):
    """missions: {key: {"split", "t_end", "a0", "a1", fam: (n, G)}}. Returns result dict."""
    X = lambda d: d[fam] if cols is None else d[fam][:, cols]
    val = [k for k, d in missions.items() if d["split"] == "val"]; A, B = split_val(val)
    cal = Calibrator(np.concatenate([X(missions[k]) for k in A]))
    PV = {m: cal.pvals(X(d)) for m, d in missions.items()}
    Z = {m: combine(p) for m, p in PV.items()}
    eps = 0.5 / (cal.n + 1); U = {m: ndtri(np.clip(1 - p, eps, 1 - eps)) for m, p in PV.items()}   # finite at p = 1
    CS = {m: cusum(u, k)[0] for m, u in U.items()}
    stat = {"max": lambda m: Z[m].max(), "cusum": lambda m: CS[m].max()}
    res = {"k": k, "n_cal": len(A), "n_thr": len(B), "groups": int(next(iter(PV.values())).shape[1])}
    k_ref = k
    for det, f in stat.items():
        h = float(np.quantile([f(k) for k in B], 1 - target)); r = {"h": h}
        for sp in ("val", "test", "ekf3", "ekf3_t10"):
            ks = [k for k, d in missions.items() if d["split"] == sp and (sp != "val" or k in B)]
            if ks: r[f"fa_{sp}"] = float(np.mean([f(k) > h for k in ks])); r[f"n_{sp}"] = len(ks)
        # alarms per flight hour on normal test (with reset)
        hours, n_al = 0.0, 0
        for k, d in missions.items():
            if d["split"] != "test": continue
            al = np.where(Z[k] > h)[0] if det == "max" else cusum(U[k], k_ref, h)[1]
            if det == "max" and len(al): al = al[np.r_[True, np.diff(al) > 1]]          # one alarm per excursion
            n_al += len(al); hours += (d["t_end"][-1] - d["t_end"][0]) / 3600
        r["alarms_per_h_test"] = n_al / max(hours, 1e-9)
        for typ in types:
            ks = [k for k, d in missions.items() if d["split"] == typ]; det_, strict, pre, dl = [], [], [], []
            for k in ks:
                d = missions[k]; t = d["t_end"]
                al = np.where(Z[k] > h)[0] if det == "max" else cusum(U[k], k_ref, h)[1]
                ta = t[al] if len(al) else np.zeros(0)
                rr = 0.0 if typ == "gnss_spoofing" else reach
                hit = ta[(ta >= d["a0"]) & (ta <= d["a1"] + rr)]
                det_.append(len(hit) > 0); strict.append(bool(np.any((ta >= d["a0"]) & (ta <= d["a1"])))); pre.append(bool(np.any(ta < d["a0"])))
                if len(hit): dl.append(hit[0] - d["a0"])
            r[typ] = {"n": len(ks), "det": float(np.mean(det_)) if ks else None, "strict": float(np.mean(strict)) if ks else None,
                      "pre": float(np.mean(pre)) if ks else None, "delay_med": float(np.median(dl)) if dl else None}
        res[det] = r
    # window AUC of z in the attack against normal test windows (reference, Mann-Whitney)
    nz = np.concatenate([Z[k] for k, d in missions.items() if d["split"] == "test"])
    res["auc_in"] = {}
    for typ in types:
        pz = [Z[k][(d["t_end"] >= d["a0"]) & (d["t_end"] <= d["a1"])] for k, d in missions.items() if d["split"] == typ]
        pz = np.concatenate(pz) if pz else np.zeros(0)
        res["auc_in"][typ] = auc(nz, pz) if len(pz) else None
    return res


def auc(neg, pos):
    allv = np.concatenate([neg, pos]); r = allv.argsort(kind="stable").argsort().astype(np.float64) + 1
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True); sums = np.zeros(len(cnt)); np.add.at(sums, inv, r); r = (sums / cnt)[inv]
    n0, n1 = len(neg), len(pos); return float((r[n0:].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))
