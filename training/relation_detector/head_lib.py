"""Relation head of the detector: error traces of the Hydra branches, window statistics, generator catalogue of
self-made disturbances, linear head (fit, store, score) and the window data of one split.
load_branch, traces, joint, generators, sub, stats, auc, fit_clf and Net are used unchanged from the analysis code the
frozen heads were fitted with; SRC holds the md5 of their source (same values as in the stored heads)."""
import ast, hashlib, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
T = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(T))
from data.dataset import build_datasets
from models import build_model
import tune_metric as TM
t0 = time.time()
def say(*x): print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)
EP, CAP = 20, 4000


def load_branch(p):
    ck = torch.load(p, map_location="cpu", weights_only=False); cfg = ck["config"]; name = cfg["model"]["name"]; D = data_for(cfg)
    sel = [D.cols.index(c) for c in cfg["columns"]]; cols = [D.cols[i] for i in sel]; names, groups = TM.channel_groups(cols)
    m = build_model(name, num_features=len(cols), window_length=int(cfg["data"]["window_length"]), model_cfg=cfg["model"][name])
    m.load_state_dict(ck["model"]); m.eval(); tg = list(cfg["hydra_targets"])
    return m, cfg, name, D, sel, names, groups, tg

@torch.no_grad()
def traces(m, name, X, names, groups, tg):
    """dict of arrays (n, T', C): signed residual traces of the target channels, one step and target hidden; state features."""
    out = {k: [] for k in ("step", "hidden", "pred", "state", "lat_step", "lat_hidden", "lat_hidden_h0", "ctx")}
    tch = [i for g in tg for i in groups[names.index(g)]]; cch = [i for i in range(X.shape[2]) if i not in tch]
    for i in range(0, len(X), 64):
        x = torch.from_numpy(X[i:i + 64])
        if name == "rssm":
            o = m._rollout(x, use_posterior=False, return_latents=True); b = m.score_burn_in
            out["ctx"].append(o["x"][:, b:, cch]); out["step"].append((o["recon_prior"] - o["x"])[:, b:, tch]); out["pred"].append(o["recon_prior"][:, b:, tch])
            st = torch.cat([o["h"], o["z"]], -1)[:, b:]; out["state"].append(torch.cat([st.mean(1), st.amax(1)], 1)); hid = []
            for g in tg:
                gm = torch.zeros(x.shape[0], m.n_groups, dtype=torch.bool); gm[:, m.group_names.index(g)] = True
                oh = m._rollout(x, use_posterior=True, gmask=gm); hid.append((oh["recon_post"] - oh["x"])[:, b:, groups[names.index(g)]])
            out["hidden"].append(torch.cat(hid, -1))
        else:
            P, N, Gn = m.patch_length, m.num_patches, m.n_groups; gi = [list(m.group_names).index(g) for g in tg]; xin = m.model_input(x)
            tt = F.normalize(m.target_tokens(x), dim=-1); pred, ctx = m._ac_forward(x, None)[:2]; pred = pred[:, 0]; rec = m.recon_from_pred(pred)
            out["ctx"].append(xin[:, P:, cch]); out["step"].append((rec - xin)[:, P:, tch]); out["pred"].append(rec[:, P:, tch])
            out["lat_step"].append((F.normalize(pred, dim=-1) - tt)[:, 1:, gi].flatten(2))
            cg = ctx.flatten(2); out["state"].append(torch.cat([cg.mean(1), cg.amax(1)], 1)); hid, lh, l0 = [], [], []; h0 = bool(getattr(m, "ac_h0_on", False))
            for g, j in zip(tg, gi):
                hd = torch.zeros(x.shape[0], N, Gn, dtype=torch.bool); hd[:, :, j] = True; fw = m._ac_forward(x, hd, h0); ph = fw[0][:, 0]
                if h0: l0.append((F.normalize(fw[2], dim=-1) - tt)[:, :, j])
                hid.append((m.recon_from_pred(ph) - xin)[:, P:, groups[names.index(g)]]); lh.append((F.normalize(ph, dim=-1) - tt)[:, 1:, j])
            out["hidden"].append(torch.cat(hid, -1)); out["lat_hidden"].append(torch.cat(lh, -1))
            if l0: out["lat_hidden_h0"].append(torch.cat(l0, -1))
    return {k: torch.cat(v).float().numpy() for k, v in out.items() if v}

def joint(trs, path):
    """trs: list of per-branch trace dicts; concatenate the signed residual channels of one path; align on the last T' steps."""
    xs = [t[path] for t in trs]; Tm = min(x.shape[1] for x in xs)
    if len({x.shape[1] for x in xs}) > 1: say("note: trace lengths differ", [x.shape[1] for x in xs], "-> last", Tm)
    return np.concatenate([x[:, -Tm:] for x in xs], 2), [x.shape[2] for x in xs]

def generators(D):
    dv, idx = D.dv, D.idxA; ix = dv.index; N = len(dv); L = D.L; cols = D.cols; c = {n: i for i, n in enumerate(cols)}
    W = np.stack([dv[int(i)].numpy() for i in idx]).astype(np.float32); mis = ix[idx, 0]
    IMU, SRV, GPI, NAV = D.G("RAW_IMU"), D.G("SERVO_OUTPUT_RAW"), D.G("GLOBAL_POSITION_INT"), D.NAV
    GYR = [c[f"RAW_IMU__{k}"] for k in ("xgyro", "ygyro", "zgyro")]; NR, NP = c["NAV_CONTROLLER_OUTPUT__nav_roll"], c["NAV_CONTROLLER_OUTPUT__nav_pitch"]
    XG, YG = c["RAW_IMU__xgyro"], c["RAW_IMU__ygyro"]
    def delay(ch, d):
        ok = ix[idx, 1] >= d; X1 = W[ok].copy()
        for r_, i in enumerate(idx[ok]):
            m, st = ix[i]; raw = np.asarray(dv.missions[m][st - d:st - d + L], dtype=np.float32); X1[r_][:, ch] = dv.normalizer(raw)[:, ch]
        return X1, ok
    def other(ch, seed):
        rng = np.random.default_rng(seed); src = np.array([next(j for j in iter(lambda: int(rng.integers(N)), None) if ix[j, 0] != ix[i, 0]) for i in idx])
        X1 = W.copy(); X1[:, :, ch] = np.stack([dv[int(j)].numpy()[:, ch] for j in src]); return X1, np.ones(len(W), bool)
    def op(f):
        X1 = W.copy(); f(X1); return X1, np.ones(len(W), bool)
    def scale(ch, k):
        def f(X): X[:, :, ch] *= k
        return op(f)
    def neg(ch):
        def f(X): X[:, :, ch] = -X[:, :, ch]
        return op(f)
    def freeze(ch):
        def f(X): X[:, :, ch] = X[:, :1, ch]
        return op(f)
    def noise(ch, seed):
        rng = np.random.default_rng(seed)
        def f(X): X[:, :, ch] += rng.normal(0, 0.5, X[:, :, ch].shape).astype(np.float32)
        return op(f)
    def swap(i, j):
        def f(X): X[:, :, [i, j]] = X[:, :, [j, i]]
        return op(f)
    G = {"null/servo_d0": lambda: delay(SRV, 0),
         "Z/servo_d2": lambda: delay(SRV, 2), "Z/gpi_d2": lambda: delay(GPI, 2), "Z/nav_d2": lambda: delay(NAV, 2), "Z/imu_d4": lambda: delay(IMU, 4),
         "H/servo": lambda: other(SRV, 31), "H/imu": lambda: other(IMU, 32), "H/gpi": lambda: other(GPI, 33),
         "S/gyro_1.3": lambda: scale(GYR, 1.3), "S/nav_rp_1.3": lambda: scale([NR, NP], 1.3), "S/servo_0.8": lambda: scale(SRV, 0.8),
         "V/nav_roll": lambda: neg([NR]), "V/xgyro": lambda: neg([XG]),
         "E/nav": lambda: freeze(NAV), "E/imu": lambda: freeze(IMU),
         "R/imu": lambda: noise(IMU, 41), "R/nav": lambda: noise(NAV, 42),
         "A/nav_rp": lambda: swap(NR, NP), "A/gyro_xy": lambda: swap(XG, YG)}
    return W, mis, G

def sub(X, n, seed):
    return X if len(X) <= n else X[np.random.default_rng(seed).choice(len(X), n, replace=False)]

def stats(e):  # 7.5: mean, log-std, lag-1 autocorrelation per channel, channel correlation (upper triangle)
    ec = e - e.mean(1, keepdims=True); acf = (ec[:, 1:] * ec[:, :-1]).sum(1) / ((ec ** 2).sum(1) + 1e-12)
    ez = ec / (e.std(1, keepdims=True) + 1e-6); C = np.einsum("ntc,ntk->nck", ez, ez) / e.shape[1]; iu = np.triu_indices(e.shape[2], 1)
    return np.concatenate([e.mean(1), np.log(e.std(1) + 1e-8), acf, C[:, iu[0], iu[1]]], 1).astype(np.float32)

def auc(s, y):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1); p = y == 1
    return float((r[p].sum() - p.sum() * (p.sum() + 1) / 2) / (p.sum() * (~p).sum()))

def fit_clf(X0, X1, kind):  # kind: lin (stats) or cnn (traces); balanced by subsampling, Adam 1e-3, batch 128 as fit_eval
    torch.manual_seed(0); n = min(len(X0), len(X1), CAP); X0, X1 = sub(X0, n, 0), sub(X1, n, 1); X = np.concatenate([X0, X1])
    mu = X.mean(0, keepdims=True) if kind == "lin" else X.reshape(-1, X.shape[-1]).mean(0); sd = (X.std(0, keepdims=True) if kind == "lin" else X.reshape(-1, X.shape[-1]).std(0)) + 1e-6
    T_ = torch.from_numpy((X - mu) / sd).float(); y = torch.from_numpy(np.r_[np.zeros(n), np.ones(n)]).float()
    net = nn.Linear(T_.shape[1], 1) if kind == "lin" else Net(T_.shape[2]); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-3 if kind == "lin" else 0)
    fw = (lambda x: net(x).squeeze(1)) if kind == "lin" else net
    for ep in range(EP):
        for b in torch.randperm(len(T_)).split(128):
            opt.zero_grad(); F.binary_cross_entropy_with_logits(fw(T_[b]), y[b]).backward(); opt.step()
    net.eval()
    def score(Z):
        with torch.no_grad(): return np.concatenate([fw(torch.from_numpy(((Z[i:i + 512] - mu) / sd).astype(np.float32))).numpy() for i in range(0, len(Z), 512)])
    return score

class Net(nn.Module):  # data_check.py / why_l2.py
    def __init__(self, c, bias=True, out=1):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(c, 64, 5, padding=2, bias=bias), nn.ReLU(), nn.Conv1d(64, 64, 5, padding=4, dilation=2, bias=bias), nn.ReLU(),
                               nn.Conv1d(64, 64, 5, padding=8, dilation=4, bias=bias), nn.ReLU())
        self.h = nn.Linear(128, out, bias=bias)
    def forward(self, x):
        z = self.f(x.transpose(1, 2)); return self.h(torch.cat([z.mean(-1), z.amax(-1)], 1)).squeeze(-1)


def _src_md5(names):
    src = Path(__file__).read_text(); tree = ast.parse(src); out = {}
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names:
            dec = "".join("@" + ast.get_source_segment(src, d) + "\n" for d in n.decorator_list)
            out[n.name] = hashlib.md5((dec + ast.get_source_segment(src, n)).encode()).hexdigest()[:8]
    return out
_M = _src_md5(["load_branch", "traces", "joint", "generators", "sub", "stats", "auc", "fit_clf", "Net"])
SRC = {**{f"why_l2v4.py:{k}": _M[k] for k in ("load_branch", "traces", "joint")}, "gen_l2v4.py:generators": _M["generators"],
       **{f"heads2.py:{k}": _M[k] for k in ("sub", "stats", "auc", "fit_clf", "Net")}}

def fit_lin_save(X0, X1):
    """= fit_clf(X0, X1, 'lin') of heads2.py step by step; returns (score, params) so the head can be stored."""
    torch.manual_seed(0); n = min(len(X0), len(X1), CAP); X0, X1 = sub(X0, n, 0), sub(X1, n, 1); X = np.concatenate([X0, X1])
    mu = X.mean(0, keepdims=True); sd = X.std(0, keepdims=True) + 1e-6
    T_ = torch.from_numpy((X - mu) / sd).float(); y = torch.from_numpy(np.r_[np.zeros(n), np.ones(n)]).float()
    net = nn.Linear(T_.shape[1], 1); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-3)
    fw = lambda x: net(x).squeeze(1)
    for ep in range(EP):
        for b in torch.randperm(len(T_)).split(128):
            opt.zero_grad(); F.binary_cross_entropy_with_logits(fw(T_[b]), y[b]).backward(); opt.step()
    net.eval()
    P = {"w": net.weight.detach().numpy()[0].astype(np.float64), "b": float(net.bias.detach()[0]), "mu": mu[0].astype(np.float64), "sd": sd[0].astype(np.float64)}
    return head_score(P), P

def head_score(P):
    """linear head from stored parameters; float32 as in fit_clf's score()"""
    w = torch.from_numpy(P["w"].astype(np.float32)); b = np.float32(P["b"]); mu, sd = P["mu"].astype(np.float32), P["sd"].astype(np.float32)
    def score(S):
        with torch.no_grad(): return np.concatenate([(torch.from_numpy(((S[i:i + 512] - mu) / sd).astype(np.float32)) @ w).numpy() + b for i in range(0, len(S), 512)]) if len(S) else np.zeros(0, np.float32)
    return score

class Data:
    """Windows of one split ('train' or 'val') of the data configuration of the checkpoints; attributes as DataL2 needs for generators()."""
    def __init__(self, cfg, split):
        dc = dict(cfg["data"])
        for k in ("dataset_dir", "telemetry_dir", "network_dir", "mission_manifest"):
            if dc.get(k): dc[k] = str((T / dc[k]).resolve())
        ds, norm = build_datasets(dc); self.dv = ds[split]; self.cols = cols = list(norm.columns); self.names, self.groups = TM.channel_groups(cols)
        self.L = self.dv.window_length; self.ix = self.dv.index
        self.NAV = [i for i in self.G("NAV_CONTROLLER_OUTPUT") if cols[i].split("__")[-1] in ("nav_roll", "nav_pitch", "nav_bearing")]
        self.idxA = None
    def G(self, *gs): return [i for g in gs if g in self.names for i in self.groups[self.names.index(g)]]
    def windows(self, idx): return np.stack([self.dv[int(i)].numpy() for i in idx]).astype(np.float32)

DATA = {}; SPLIT = ["train"]
def data_for(cfg):  # one data configuration for all branches (as why_l2v4 tool test 3)
    key = json.dumps(cfg["data"], sort_keys=True, default=str) + SPLIT[0]
    if key not in DATA: DATA[key] = Data(cfg, SPLIT[0])
    assert len({k[:-len(SPLIT[0])] for k in DATA if k.endswith(SPLIT[0])}) == 1, "branches with different data configurations"
    return DATA[key]

class Sub:
    """view of a window dataset restricted to the windows `keep` (positions); generators() then draws H sources only from it"""
    def __init__(self, dv, keep):
        self.dv, self.keep = dv, np.asarray(keep); self.index = dv.index[self.keep]; self.missions = dv.missions
        self.normalizer = dv.normalizer; self.window_length = dv.window_length
    def __len__(self): return len(self.keep)
    def __getitem__(self, i): return self.dv[int(self.keep[i])]

def mission_halves(ix, seed=0):
    """E2: T1/T2 = halves of the missions of the split (rng seed, one draw per mission in sorted order)"""
    um = np.unique(ix[:, 0]); h = dict(zip(um, np.random.default_rng(seed).integers(2, size=len(um)))); return np.array([h[m] for m in ix[:, 0]])

def joint_traces(br, X):
    trs = [traces(m, nm, X[:, :, sel], names, groups, tg) for (m, cfg, nm, _, sel, names, groups, tg) in br]
    return {p: joint(trs, p) for p in ("step", "hidden")}
