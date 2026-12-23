"""Comparison methods without a world model, on the raw normalized channels, as score columns for mission_scores.py
(tag BASE...). One column per message group, so that they pass the same mission-level stage as the detector branches.
Fitted on normal training missions only; no parameter is tuned.
  zmax/G        max |x| over window and channels of group G (x = channel normalized on train)
  dzmax/G       max |x_t - x_t-1| / sd of the step on train, over window and channels of G
  cusum_{lvl,step}{90,97.5}/G   S_t = max(0, S_t-1 + q_t - nu), q = mean over the channels of G of x^2 (lvl) or of the
                squared standardized step (step), nu = percentile of q on train; S starts at take-off + 20 s (start rule
                S-A), no reset; window score = max of S over the last `stride` steps
  iforest       isolation forest on mean, sd, min, max per channel of the window (200 trees, 4096 samples per tree)
  gps_ekf       max horizontal distance GPS_RAW_INT - GLOBAL_POSITION_INT in the window [m]"""
import numpy as np
import tune_metric as TM

NU_PCT, N_FIT, N_FOREST, START_S = (90, 97.5), 200, 32768, 20.0


def scored_from(x, alt_col, fr):
    """First step of the start rule S-A: START_S after the first step with relative_alt >= 10 m (mm in the data)."""
    up = np.flatnonzero(x[:, alt_col] >= 10000.0)
    return int(up[0] + round(START_S * fr)) if len(up) else int(30 * fr)


def cusum(q, nu):
    S = np.zeros(q.shape[1]); out = np.empty_like(q)
    for i in range(len(q)):
        S = np.maximum(0.0, S + q[i] - nu); out[i] = S
    return out


class Baselines:
    def __init__(self, train, norm, L, fr, stride):
        from sklearn.ensemble import IsolationForest
        self.norm, self.fr, self.stride = norm, fr, stride; cols = list(norm.columns); self.g, self.ix = TM.channel_groups(cols)
        self.alt = cols.index("GLOBAL_POSITION_INT__relative_alt")
        self.pos = [cols.index(f"{m}__{c}") for m in ("GPS_RAW_INT", "GLOBAL_POSITION_INT") for c in ("lat", "lon")]
        fit = [np.asarray(train.missions[j], np.float32) for j in np.random.default_rng(0).permutation(len(train.missions))[:N_FIT]]
        xs = [norm(x) for x in fit]; dx = np.concatenate([np.diff(x, axis=0) for x in xs]).astype(np.float64)
        self.sd = dx.std(0); self.sd[self.sd < 1e-6] = 1.0
        q = np.concatenate([self.q(xn)[scored_from(x, self.alt, fr):] for x, xn in zip(fit, xs)])
        self.nu = np.concatenate([np.percentile(q, p, axis=0) for p in NU_PCT])
        self.forest = IsolationForest(n_estimators=200, max_samples=4096, random_state=0, n_jobs=1).fit(self.feats(TM.sample_windows(train, N_FOREST, seed=0)))
        cu = [f"cusum_{k}{p:g}/{g}" for p in NU_PCT for k in ("lvl", "step") for g in self.g]
        self.names = [f"{m}/{g}" for m in ("zmax", "dzmax") for g in self.g] + ["iforest", "gps_ekf"] + cu
        self.cusum_cols = np.arange(len(self.names) - len(cu), len(self.names))

    def q(self, xn):
        """(T, 2 G): level and step statistic per group."""
        d = np.diff(xn, axis=0, prepend=xn[:1]) / self.sd
        return np.concatenate([np.stack([(v[:, i].astype(np.float64) ** 2).mean(1) for i in self.ix], 1) for v in (xn, d)], 1)

    @staticmethod
    def feats(W): return np.concatenate([W.mean(1), W.std(1), W.min(1), W.max(1)], 1)

    def window_scores(self, W):
        z = np.abs(W).max(1); d = (np.abs(np.diff(W, axis=1)) / self.sd).max(1); p = self.norm.inverse(W)[:, :, self.pos]
        out = [z[:, i].max(1) for i in self.ix] + [d[:, i].max(1) for i in self.ix] + [-self.forest.score_samples(self.feats(W)), np.hypot(p[..., 0] - p[..., 2], p[..., 1] - p[..., 3]).max(1)]
        return np.concatenate([np.stack(out, 1), np.full((len(W), len(self.cusum_cols)), np.nan)], 1).astype(np.float32)

    def cusum_scores(self, xn, x, ends):
        s = min(scored_from(x, self.alt, self.fr), len(xn)); S = np.zeros((len(xn), len(self.nu)))
        S[s:] = cusum(np.tile(self.q(xn)[s:], (1, len(NU_PCT))), self.nu)
        return np.stack([S[max(e - self.stride + 1, 0):e + 1].max(0) for e in ends]).astype(np.float32)
