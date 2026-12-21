"""Detector on the window level: branch score = max of the robustly normalized columns of the branch (median/IQR on the
train windows; relation head on its T2 calibration windows); per-branch empirical calibration on the T2 windows,
p_b = (1 + #{T2 >= s}) / (n + 1); window score = -log10(min_b p_b); one threshold per variant at the 1 % of T2 windows
with the highest score. A dump is a dict with names, okcols and arrays (train, cal, ...) of raw score columns."""
import numpy as np


class Branch:
    def __init__(self, d, keep, norm_key="train", label=""):
        self.d, self.label = d, label; self.ix = [i for i, (n, o) in enumerate(zip(d["names"], d["okcols"])) if o and keep(n)]; assert self.ix, ("empty branch", label)
        r = d[norm_key][:, self.ix]; self.med = np.median(r, 0); self.iqr = np.maximum(np.percentile(r, 75, 0) - np.percentile(r, 25, 0), 1e-12)
    def __call__(self, key, cols=None):
        return ((self.d[key][:, self.ix] - self.med) / self.iqr).max(1)

class Kopf(Branch):  # head branch: columns by name (final or held-out heads), normalized on T2
    def __init__(self, d, cols, label):
        self.d, self.label = d, label; self.ix = [d["names"].index(c) for c in cols]; r = d["cal"][:, self.ix]
        self.med = np.median(r, 0); self.iqr = np.maximum(np.percentile(r, 75, 0) - np.percentile(r, 25, 0), 1e-12)

class System:
    def __init__(self, branches):
        self.br = branches; cal = np.stack([b("cal") for b in branches], 1); self.n = len(cal); self.srt = [np.sort(cal[:, j]) for j in range(cal.shape[1])]
        self.thr = float(np.quantile(self.score("cal"), 0.99))
    def pv(self, key):
        S = np.stack([b(key) for b in self.br], 1)
        return np.stack([(1 + self.n - np.searchsorted(self.srt[j], S[:, j], side="left")) / (self.n + 1) for j in range(S.shape[1])], 1)
    def score(self, key): return -np.log10(self.pv(key).min(1))
    def arg(self, key): return self.pv(key).argmin(1)
