"""
Hydra tools.

    python hydra_tools.py merge  <out.pt> <part1.pt> <part2.pt> ...   branch processes (train_branches) -> full Hydra
    python hydra_tools.py export <hydra.pt> <out_dir>                  one standalone checkpoint per branch

merge: the parts are Hydra checkpoints of the SAME epoch, trained with model.hydra.train_branches; their configs must
agree except for train_branches (in particular branch_data). Never merge best.pt (each process selects its own epoch).

export: per branch a checkpoint in the format of train.py ({"model", "config", "epoch"}) whose config is a plain
RSSM / MTS-JEPA config (window_relative restricted to the branch channels) plus "columns" = the input columns of the
branch. The evaluation tools load the data from config["data"] (all columns) and select these columns with
select_columns(); without "columns" the tools behave as before.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

from data import get_feature_columns
from models import build_model


def _hydra_from_cfg(cfg: dict):
    hc = copy.deepcopy(cfg["model"]["hydra"]); hc.pop("train_branches", None)
    F_ = len(get_feature_columns(cfg["data"].get("features"), cfg["data"].get("heading_repr", "linear")))
    return build_model("hydra", F_, int(cfg["data"]["window_length"]), hc)


def merge(out: str, parts: list[str]) -> None:
    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in parts]
    ref = copy.deepcopy(cks[0]["config"]); ref["model"]["hydra"].pop("train_branches", None)
    for p, c in zip(parts, cks):
        k = copy.deepcopy(c["config"]); k["model"]["hydra"].pop("train_branches", None)
        for sec in ("data", "model"):
            if json.dumps(k[sec], sort_keys=True, default=str) != json.dumps(ref[sec], sort_keys=True, default=str):
                raise ValueError(f"{p}: config section {sec} differs from {parts[0]}")
    ep = {c.get("epoch") for c in cks}
    if len(ep) != 1:
        raise ValueError(f"parts from different epochs: {ep}")
    hy = _hydra_from_cfg(ref)
    hy.merge_branch_states([c["model"] for c in cks])
    torch.save({"model": hy.state_dict(), "config": ref, "epoch": ep.pop(), "parts": parts}, out)
    print("merged", out, hy.branch_names)


def export(path: str, out_dir: str) -> None:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    hy = _hydra_from_cfg(ck["config"]); hy.load_state_dict(ck["model"], strict=True)
    od = Path(out_dir); od.mkdir(parents=True, exist_ok=True)
    for n in hy.branch_names:
        e = hy.export_branch(n)
        cfg = copy.deepcopy(ck["config"]); cfg["model"] = {"name": e["family"], e["family"]: e["config"]}
        cfg["columns"] = e["columns"]; cfg["hydra_branch"] = n; cfg["hydra_source"] = str(path)
        cfg["hydra_targets"] = list(hy.targets[n]); cfg["hydra_family"] = e["family"]
        torch.save({"model": e["state"], "config": cfg, "epoch": ck.get("epoch")}, od / f"{n}.pt")
        print("exported", n, len(e["columns"]), "columns ->", od / f"{n}.pt")


# ----------------------------------------------------------------------
# Column selection for the evaluation tools
# ----------------------------------------------------------------------

class _MissionsView:
    """Lazy per-mission arrays restricted to the columns `sel` (no copy of the whole dataset)."""

    def __init__(self, missions, sel):
        self.m, self.sel = missions, sel

    def __len__(self):
        return len(self.m)

    def __getitem__(self, j):
        return self.m[j][:, self.sel]

    def __iter__(self):
        return (self[j] for j in range(len(self)))


class ColumnView(torch.utils.data.Dataset):
    """Window dataset restricted to the columns `sel` (indices): windows and `missions` sliced, other attributes
    from the wrapped dataset."""

    def __init__(self, ds, sel):
        self.ds, self.sel = ds, list(sel)
        if hasattr(ds, "missions"):
            self.missions = _MissionsView(ds.missions, self.sel)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.ds[i][:, self.sel]

    def __getattr__(self, k):
        return getattr(self.__dict__["ds"], k)


class NormView:
    def __init__(self, norm, sel):
        self.mean, self.std = norm.mean[sel], norm.std[sel]
        self.columns = [norm.columns[i] for i in sel]

    def transform(self, x):
        return (x - self.mean) / self.std

    __call__ = transform  # as data.preprocessing.Normalizer

    def inverse(self, x):
        return x * self.std + self.mean


def select_columns(cfg: dict, ds: dict, norm):
    """(datasets, normalizer) restricted to cfg["columns"] (exported Hydra branch); unchanged without it."""
    cols = cfg.get("columns")
    if not cols:
        return ds, norm
    sel = [list(norm.columns).index(c) for c in cols]
    return {k: ColumnView(v, sel) for k, v in ds.items()}, NormView(norm, np.array(sel))


# ----------------------------------------------------------------------
# Branch score of an exported branch (columns as Hydra.score_columns)
# ----------------------------------------------------------------------

class _ScoreShim:
    """Minimal stand-in for Hydra so that Hydra._rssm_columns / _jepa_columns run on an exported branch model
    unchanged (same code, so the columns equal Hydra.score_columns of that branch)."""

    def __init__(self, family):
        self.family = family

    def _has_heads(self, b):
        from models.hydra.model import Hydra
        return Hydra._has_heads(self, b)


def is_branch(cfg: dict) -> bool:
    return bool(cfg.get("hydra_branch"))


def branch_column_names(cfg: dict, model) -> list[str]:
    """Names of the raw score columns of an exported branch, as Hydra.column_names() for this branch."""
    n = cfg["hydra_branch"]; sh = _ScoreShim(cfg["hydra_family"]); out = []
    for g in cfg["hydra_targets"]:
        out += [f"{n}/{g}/step", f"{n}/{g}/hidden"]
    if sh._has_heads(model):
        out.append(f"{n}/inv")
    return out


@torch.no_grad()
def branch_score_columns(cfg: dict, model, x: torch.Tensor) -> torch.Tensor:
    """Raw score columns (B, C) of an exported branch on its own columns (x = window restricted to cfg["columns"])."""
    from models.hydra.model import Hydra
    sh = _ScoreShim(cfg["hydra_family"])
    f = Hydra._rssm_columns if cfg["hydra_family"] == "rssm" else Hydra._jepa_columns
    return torch.stack(f(sh, model, x, list(cfg["hydra_targets"])), dim=1)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "merge":
        merge(sys.argv[2], sys.argv[3:])
    elif cmd == "export":
        export(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(__doc__)
