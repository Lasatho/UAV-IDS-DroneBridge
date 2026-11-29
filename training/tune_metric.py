"""Tuning objective on normal data only (decision Lasse 2026-11-11; Vault modellumbau_rssm_mtsjepa,
"Entscheidungsvorlage Trainingsziel und Zielmetrik").

Neither the training/validation loss nor the mean anomaly score measures the suitability as an IDS, and tuning on
the attacks would fit the method to the five attack types considered. The objective therefore uses normal validation
windows only and a catalogue of generic disturbances fixed before any tuning:

  J = (a + b + c) / 3, lower is better, each term in [0, 1]
  a  prediction error relative to a trivial reference (RSSM: per channel MSE of the one-step prior prediction over
     MSE of "last value", in the model's input space, capped at 1, mean over channels; MTS-JEPA: token error relative
     to the spread of the targets per group, norm_loss, capped at 1, mean over groups)
  b  1 - information content of the representation: linear ridge probe (split by window) from the model's state
     (RSSM: h_t and posterior z_t per step) or target tokens (MTS-JEPA: per group, patch means of its own channels)
     to the current input values; mean R^2 over non-constant channels, clipped to [0, 1]
  c  2 * (1 - mean AUC) over the disturbance catalogue: for every channel group (message type / radio direction) and
     type, the disturbance starts at the middle of the window on all non-constant channels of the group:
     offset (+1 and +3 x the within-window sd), drift (ramp to 1 and 3 x sd), freeze (hold the value),
     noise (1 and 3 x the sd of the step), delay (4 steps = 1 s). AUC of the model's own window anomaly score,
     disturbed against clean (same windows). 8 variants x 7 groups.
The catalogue is generic (sensor faults and manipulations of any kind), not derived from the attack types.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

CATALOGUE = (("offset", 1.0), ("offset", 3.0), ("drift", 1.0), ("drift", 3.0), ("freeze", 0.0),
             ("noise", 1.0), ("noise", 3.0), ("delay", 4.0))


def sample_windows(dataset, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(dataset), min(n, len(dataset)), replace=False)
    return np.stack([dataset[int(i)].numpy() for i in idx]).astype(np.float32)


def channel_groups(columns: list[str]) -> tuple[list[str], list[list[int]]]:
    names = list(dict.fromkeys(c.split("__")[0] for c in columns))
    return names, [[i for i, c in enumerate(columns) if c.split("__")[0] == g] for g in names]


def auc(neg: np.ndarray, pos: np.ndarray) -> float:
    """P(pos > neg) + 0.5 P(tie) (Mann-Whitney)."""
    allv = np.concatenate([neg, pos]); r = allv.argsort().argsort().astype(np.float64) + 1
    # average ranks for ties
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.zeros(len(cnt)); np.add.at(sums, inv, r); r = (sums / cnt)[inv]
    n0, n1 = len(neg), len(pos)
    return float((r[n0:].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


def disturb(W: np.ndarray, ch: list[int], kind: str, m: float, sd: np.ndarray, sd_step: np.ndarray, seed: int = 0) -> np.ndarray:
    X = W.copy(); T = W.shape[1]; h = T // 2; ch = np.asarray(ch)
    if kind == "offset":
        X[:, h:, ch] += m * sd[ch]
    elif kind == "drift":
        X[:, h:, ch] += np.linspace(0, 1, T - h, dtype=np.float32)[None, :, None] * (m * sd[ch])[None, None, :]
    elif kind == "freeze":
        X[:, h:, ch] = W[:, h - 1:h, ch]
    elif kind == "noise":
        X[:, h:, ch] += np.random.default_rng(seed).standard_normal((W.shape[0], T - h, len(ch))).astype(np.float32) * (m * sd_step[ch])
    elif kind == "delay":
        d = int(m); X[:, h:, ch] = W[:, h - d:T - d, ch]
    else:
        raise ValueError(kind)
    return X


@torch.no_grad()
def window_scores(model, X: np.ndarray, device, bs: int = 64) -> np.ndarray:
    model.eval()
    return np.concatenate([model.anomaly_score(torch.from_numpy(X[i:i + bs]).to(device)).float().cpu().numpy()
                           for i in range(0, len(X), bs)])


def term_c(model, W: np.ndarray, columns: list[str], device) -> tuple[float, dict]:
    names, groups = channel_groups(columns)
    sd = W.std(1).mean(0); sd_step = np.diff(W, axis=1).std(1).mean(0)
    s0 = window_scores(model, W, device); res = {}
    for g, ix in zip(names, groups):
        ch = [i for i in ix if sd[i] > 1e-6]
        if not ch:
            continue
        for kind, m in CATALOGUE:
            res[f"{kind}{m:g}/{g}"] = auc(s0, window_scores(model, disturb(W, ch, kind, m, sd, sd_step), device))
    mean_auc = float(np.mean(list(res.values())))
    return float(np.clip(2 * (1 - mean_auc), 0, 1)), {"auc_mean": mean_auc, **{f"auc/{k}": v for k, v in res.items()}}


def _ridge_r2(Z: np.ndarray, Y: np.ndarray, split: np.ndarray, lam: float = 1.0) -> np.ndarray:
    Z1 = np.hstack([Z.astype(np.float64), np.ones((len(Z), 1))]); tr, te = split, ~split
    W_ = np.linalg.solve(Z1[tr].T @ Z1[tr] + lam * np.eye(Z1.shape[1]), Z1[tr].T @ Y[tr].astype(np.float64))
    E = Y[te] - Z1[te] @ W_; V = ((Y[te] - Y[te].mean(0)) ** 2).sum(0)
    return 1 - (E ** 2).sum(0) / np.maximum(V, 1e-12)


@torch.no_grad()
def terms_ab(model, model_name: str, W: np.ndarray, device, bs: int = 64) -> tuple[float, float, dict]:
    model.eval(); info = {}
    if model_name == "rssm":
        B0 = int(model.score_burn_in); num, den, feats, xs = 0.0, 0.0, [], []
        for i in range(0, len(W), bs):
            out = model._rollout(torch.from_numpy(W[i:i + bs]).to(device), use_posterior=False, return_latents=True)
            x = out["x"]; e = (out["recon_prior"] - x)[:, B0:] ** 2; p = (x[:, 1:] - x[:, :-1])[:, B0 - 1:] ** 2
            num = num + e.sum((0, 1)).double(); den = den + p.sum((0, 1)).double()
            feats.append(torch.cat([out["h"], out["z"]], -1)[:, B0:].cpu().numpy()); xs.append(x[:, B0:].cpu().numpy())
        ok = (den > 1e-9).cpu().numpy(); ratio = (num / den.clamp(min=1e-12)).cpu().numpy()
        a = float(np.minimum(ratio[ok], 1.0).mean())
        Fz = np.concatenate(feats); X = np.concatenate(xs); nw, T = Fz.shape[0], Fz.shape[1]
        split = np.repeat(np.arange(nw) % 2 == 0, T)
        Y = X.reshape(nw * T, -1); keep = Y.std(0) > 1e-6
        r2 = _ridge_r2(Fz.reshape(nw * T, -1), Y[:, keep], split)
        info.update({"a_ratio_median": float(np.median(ratio[ok]))})
    else:
        if not getattr(model, "group_tokens", False):
            raise NotImplementedError("the composite objective for MTS-JEPA needs group_tokens (val_stats, per-group tokens)")
        acc = None; toks = []
        for i in range(0, len(W), bs):
            w = torch.from_numpy(W[i:i + bs]).to(device); st = model.val_stats(w)
            acc = st if acc is None else {k: acc[k] + st[k] for k in acc}
            toks.append(F.normalize(model.target_tokens(w), dim=-1).cpu().numpy())
        D = acc["t_sum"].shape[-1]; n = acc["t_n"]; m_ = acc["t_sum"] / n.unsqueeze(-1)
        spread = (1 - ((m_ ** 2).sum(-1) * n - 1) / (n - 1)).clamp(min=1e-6)
        norm = (acc["err_sum"] / acc["err_n"].clamp(min=1) * D / 2 / spread).cpu().numpy()
        a = float(np.minimum(norm, 1.0)[(acc["err_n"] > 0).cpu().numpy()].mean())  # target groups only
        TG = np.concatenate(toks); N, P = model.num_patches, model.patch_length
        Xm = (model.win_rel(torch.from_numpy(W).to(device)).cpu().numpy() if getattr(model, "win_rel", None) is not None else W)
        Xp = Xm.reshape(len(W), N, P, -1).mean(2); split = np.repeat(np.arange(len(W)) % 2 == 0, N)
        r2 = []
        for g, ix in enumerate(model.groups):
            Y = Xp[:, :, ix].reshape(-1, len(ix)); keep = Y.std(0) > 1e-6
            if keep.any(): r2.append(_ridge_r2(TG[:, :, g].reshape(-1, TG.shape[-1]), Y[:, keep], split))
        r2 = np.concatenate(r2)
    b = float(1 - np.clip(r2, 0, 1).mean())
    info.update({"r2_mean": float(np.clip(r2, 0, 1).mean())})
    return a, b, info


def composite(model, model_name: str, W: np.ndarray, columns: list[str], device, terms: str = "abc") -> tuple[float, dict]:
    """J = mean of the selected terms (default a, b, c). terms "ab" (training.composite_terms): prediction measures only,
    the disturbance catalogue c (separability of synthetic disturbances, a detection measure) is neither computed nor
    used (decided Lasse 2026-11-15: model selection on the prediction of normal flight only)."""
    if not terms or set(terms) - set("abc") or len(set(terms)) != len(terms):
        raise ValueError(f"composite terms must be a non-empty subset of 'abc', got {terms!r}")
    a, b, info = terms_ab(model, model_name, W, device)
    parts = {"a": a, "b": b, **info}
    if "c" in terms:
        c, cinfo = term_c(model, W, columns, device)
        parts.update({"c": c, **cinfo})
    J = sum(parts[t] for t in terms) / len(terms)
    return J, {"J": J, **parts}
