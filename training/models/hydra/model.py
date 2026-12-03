"""
Hydra: one detector made of branches, each an independent RSSM or MTS-JEPA over its own channel groups.

Vault Training/entwurf_hydra (approved Lasse 2026-12-03): two Hydra models, one per family (`family` rssm or
mts_jepa), each with the branches pos, imu, servo, ctrl, radio, open. A branch checks one physical consistency
relation and gets exactly the groups of that relation:

    targets  - predicted and scored (RSSM target_groups, MTS-JEPA ac_target_groups)
    context  - encoder input only (no loss, no score)
    action   - the action group of the family's ac variant (input only); optional
    prior_extra (RSSM only) - groups fed to the prior at the same tick (ac_prior_extra)

Every branch is a full model of its family built from `base` (the family's model options) merged with the branch's
`overrides`; branches share no parameters (v0: no shared embedding, Vault entwurf_hydra "Abweichung v0").
window_relative is applied once on the full window (its origin channels can lie in another group, e.g. GPS relative
to the fused position), the branches get the transformed channels. `exclude_channels` drops single channels from every
branch (e.g. the position-derived NAV_CONTROLLER_OUTPUT fields).

Training loss = sum of the branch losses (disjoint parameters, so each branch gets only its own gradient); gradient
clipping per branch (clip_param_groups). Score columns per branch (score_columns): per target group the one-step
score and the hidden-group score (the group hidden over the whole window, predicted from the branch's other inputs),
plus the inverse-dynamics residual where the branch has action heads. Each column is robustly normalized
(median / IQR of normal training windows, calibrate()); branch score = maximum of its columns, Hydra score =
maximum over all columns.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from ..base import AnomalyDetectionModel
from ..window_relative import WindowRelative

FAMILIES = ("rssm", "mts_jepa")


def group_order(columns: list[str]) -> list[str]:
    """Channel groups (MAVLink message / radio direction, prefix of the column) in column order."""
    return list(dict.fromkeys(c.split("__")[0] for c in columns))


def branch_layout(columns: list[str], spec: dict, exclude_channels=()) -> tuple[list[int], list[str]]:
    """(channel indices into the full window, group names in column order) of one branch."""
    want = set(spec.get("targets") or []) | set(spec.get("context") or []) | set(spec.get("prior_extra") or [])
    if spec.get("action"):
        want.add(spec["action"])
    known = set(group_order(columns))
    unknown = sorted(want - known)
    if unknown:
        raise ValueError(f"branch groups not in the data: {unknown}")
    excl = set(exclude_channels or ())
    idx = [i for i, c in enumerate(columns) if c.split("__")[0] in want and c not in excl]
    names = [g for g in group_order([columns[i] for i in idx])]
    return idx, names


def branch_config(family: str, base: dict, spec: dict, columns: list[str], exclude_channels=(),
                  branch_data: dict | None = None) -> tuple[list[int], dict]:
    """(channel indices, constructor options) of one branch: base + overrides + groups + target/action settings +
    the data-dependent per-channel options computed by train.py for this branch (branch_data)."""
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}, got {family!r}")
    idx, names = branch_layout(columns, spec, exclude_channels)
    sub = [columns[i] for i in idx]
    cfg = copy.deepcopy(base)
    cfg.update(copy.deepcopy(spec.get("overrides") or {}))
    cfg["groups"] = [[j for j, c in enumerate(sub) if c.split("__")[0] == g] for g in names]
    cfg["group_names"] = names
    cfg["window_relative"] = None
    targets = list(spec["targets"])
    action = spec.get("action")
    if family == "rssm":
        cfg["target_groups"] = targets
        cfg["ac"] = action is not None
        if action is not None:
            cfg["ac_action_group"] = action
        cfg["ac_prior_extra"] = list(spec["prior_extra"]) if spec.get("prior_extra") else None
    else:
        if spec.get("prior_extra"):
            raise ValueError("prior_extra is an RSSM option")
        if action is None:
            raise ValueError("MTS-JEPA branches need an action group (ac); use a nominal one with ac_use_action false")
        cfg["ac"] = True
        cfg["ac_action_group"] = action
        cfg["ac_target_groups"] = targets
    for k, v in (branch_data or {}).items():
        cfg[k] = copy.deepcopy(v)
    return idx, cfg


class Hydra(AnomalyDetectionModel):
    def __init__(
        self,
        num_features: int,
        window_length: int,
        family: str,
        base: dict,
        branches: dict,
        columns: list[str],
        exclude_channels: list[str] | None = None,
        window_relative: dict | None = None,
        branch_data: dict | None = None,
        train_branches: list[str] | None = None,
    ):
        super().__init__(num_features, window_length)
        from .. import build_model  # registry (avoids the import cycle at module load)
        if len(columns) != num_features:
            raise ValueError("columns needs one name per feature")
        if not branches:
            raise ValueError("Hydra needs at least one branch")
        self.family = family
        self.columns = list(columns)
        self.win_rel = WindowRelative(window_relative) if window_relative else None
        # train_branches (opt-in, default all): build only these branches, so the branches can be trained in parallel
        # processes (Vault entwurf_hydra 10.3 option 3); merge_branch_states joins them into the full Hydra
        self.train_branches = list(train_branches) if train_branches else None
        if self.train_branches and [b for b in self.train_branches if b not in branches]:
            raise ValueError(f"train_branches not in branches: {self.train_branches}")
        self.branch_names = [n for n in branches if not self.train_branches or n in self.train_branches]
        self.branch = nn.ModuleDict()
        for name in self.branch_names:
            spec = branches[name]
            idx, cfg = branch_config(family, base, spec, columns, exclude_channels, (branch_data or {}).get(name))
            self.register_buffer(f"idx_{name}", torch.tensor(idx, dtype=torch.long), persistent=False)
            self.branch[name] = build_model(family, num_features=len(idx), window_length=window_length, model_cfg=cfg)
        self.targets = {n: list(branches[n]["targets"]) for n in self.branch_names}
        self._cfg = {"family": family, "base": base, "branches": branches, "columns": columns,
                     "exclude_channels": exclude_channels, "window_relative": window_relative, "branch_data": branch_data}
        cols = self.column_names()
        # robust normalization of the score columns (calibrate); persistent, so a checkpoint keeps it
        self.register_buffer("calib_med", torch.zeros(len(cols)))
        self.register_buffer("calib_iqr", torch.ones(len(cols)))
        self.register_buffer("calibrated", torch.tensor(False))

    # ------------------------------------------------------------------

    def model_input(self, batch: torch.Tensor) -> torch.Tensor:
        return self.win_rel(batch) if self.win_rel is not None else batch

    def branch_input(self, name: str, x: torch.Tensor) -> torch.Tensor:
        """Channels of branch `name` from a window already in the model input space (model_input)."""
        return x.index_select(2, getattr(self, f"idx_{name}"))

    def training_step(self, batch: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.model_input(batch)
        loss, out = 0.0, {}
        for name in self.branch_names:
            o = self.branch[name].training_step(self.branch_input(name, x))
            loss = loss + o["loss"]
            for k, v in o.items():
                out[f"{name}/{k}"] = v.detach()
        out["loss"] = loss
        return out

    def on_train_batch_end(self) -> None:
        for b in self.branch.values():
            b.on_train_batch_end()

    def clip_param_groups(self) -> list[list[nn.Parameter]]:
        """One clipping group per branch, so a gradient spike of one branch does not scale down the others."""
        return [[p for p in self.branch[n].parameters() if p.requires_grad] for n in self.branch_names]

    # ------------------------------------------------------------------
    # Scores
    # ------------------------------------------------------------------

    def _has_heads(self, b) -> bool:
        return bool(getattr(b, "ac_heads", False)) if self.family == "rssm" else bool(getattr(b, "ac_heads_on", False))

    def column_names(self) -> list[str]:
        cols = []
        for n in self.branch_names:
            for g in self.targets[n]:
                cols += [f"{n}/{g}/step", f"{n}/{g}/hidden"]
            if self._has_heads(self.branch[n]):
                cols.append(f"{n}/inv")
        return cols

    @torch.no_grad()
    def _rssm_columns(self, b, x: torch.Tensor, targets: list[str]) -> list[torch.Tensor]:
        el = b.element_scores(x)[:, b.score_burn_in:]                                   # (B, T, F) one step
        cols = []
        for g in targets:
            ch = b.groups[b.group_names.index(g)]
            cols.append(el[:, :, ch].mean(dim=(1, 2)))
            cols.append(b.set_scores(x, [[g]])[:, 0])
        if self._has_heads(b):
            cols.append(b.head_scores(x)["inv"])
        return cols

    @torch.no_grad()
    def _jepa_columns(self, b, x: torch.Tensor, targets: list[str]) -> list[torch.Tensor]:
        b.eval()
        B, N, G = x.shape[0], b.num_patches, b.n_groups
        # one step = horizon-1 prediction with nothing hidden (never the same-patch query: it would see the group)
        if b.ac_score == "token":
            sc = b._ac_errors(x)[0][:, 0]                                                # (B, N, G)
            v = (torch.arange(N, device=x.device) >= 1).view(1, N, 1).expand(B, N, G)
        else:
            sc, v = b._ac_recon_scores(x, None)
        cols = []
        for g in targets:
            gi = b.group_names.index(g)
            vg = v[:, :, gi].float()
            cols.append((sc[:, :, gi] * vg).sum(1) / vg.sum(1).clamp(min=1))
            cols.append(b.set_scores(x, [[g]])[:, 0])
        if self._has_heads(b):
            cols.append(b.head_scores(x)["inv"])
        return cols

    @torch.no_grad()
    def score_columns(self, batch: torch.Tensor) -> torch.Tensor:
        """Raw score columns (B, C) in the order of column_names()."""
        self.eval()
        x = self.model_input(batch)
        cols = []
        for n in self.branch_names:
            b, xb = self.branch[n], self.branch_input(n, x)
            f = self._rssm_columns if self.family == "rssm" else self._jepa_columns
            cols += f(b, xb, self.targets[n])
        return torch.stack(cols, dim=1)

    @torch.no_grad()
    def calibrate(self, columns: torch.Tensor) -> None:
        """Median / IQR per column from raw score columns (n, C) of normal training windows."""
        q = torch.quantile(columns.float(), torch.tensor([0.25, 0.5, 0.75], device=columns.device), dim=0)
        self.calib_med.copy_(q[1]); self.calib_iqr.copy_((q[2] - q[0]).clamp(min=1e-12))
        self.calibrated.fill_(True)

    @torch.no_grad()
    def normalized_columns(self, batch: torch.Tensor) -> torch.Tensor:
        if not bool(self.calibrated):
            raise RuntimeError("Hydra scores need calibrate() on normal training windows first")
        return (self.score_columns(batch) - self.calib_med) / self.calib_iqr

    @torch.no_grad()
    def branch_scores(self, batch: torch.Tensor) -> dict[str, torch.Tensor]:
        """Branch score (B,) = maximum of the branch's normalized columns."""
        z = self.normalized_columns(batch)
        names = self.column_names()
        return {n: z[:, [i for i, c in enumerate(names) if c.split("/")[0] == n]].max(1).values for n in self.branch_names}

    @torch.no_grad()
    def anomaly_score(self, batch: torch.Tensor) -> torch.Tensor:
        return self.normalized_columns(batch).max(1).values

    # ------------------------------------------------------------------
    # Branch processes and export
    # ------------------------------------------------------------------

    def merge_branch_states(self, parts: list[dict]) -> None:
        """Load the branches of this (full) Hydra from the state dicts of Hydra checkpoints trained with
        train_branches; every branch must come from exactly one part."""
        seen = set()
        for sd in parts:
            names = {k.split(".")[1] for k in sd if k.startswith("branch.")}
            dup = names & seen
            if dup:
                raise ValueError(f"branches in more than one part: {sorted(dup)}")
            seen |= names
            for n in names:
                pre = f"branch.{n}."
                self.branch[n].load_state_dict({k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}, strict=True)
        missing = set(self.branch_names) - seen
        if missing:
            raise ValueError(f"branches without a part: {sorted(missing)}")

    def export_branch(self, name: str) -> dict:
        """Branch `name` as a standalone model of its family: {"family", "config" (constructor options with
        window_relative restricted to the branch channels), "columns" (input columns, in order), "state"}. Its input is
        the raw window restricted to `columns`; window_relative is exact because every origin channel of the branch
        lies inside the branch (checked)."""
        c = self._cfg
        idx, cfg = branch_config(c["family"], c["base"], c["branches"][name], c["columns"], c["exclude_channels"] or (),
                                 (c["branch_data"] or {}).get(name))
        wr = c["window_relative"]
        if wr:
            pos = {g: i for i, g in enumerate(idx)}
            keep = [k for k, j in enumerate(wr["idx"]) if j in pos]
            bad = [wr["columns"][k] for k in keep if wr["origin"][k] not in pos]
            if bad:
                raise ValueError(f"branch {name}: window_relative origin outside the branch for {bad}")
            cfg["window_relative"] = {key: ([pos[wr[key][k]] for k in keep] if key in ("idx", "origin")
                                            else [wr[key][k] for k in keep]) for key in wr}
        return {"family": c["family"], "config": cfg, "columns": [c["columns"][i] for i in idx],
                "state": self.branch[name].state_dict()}

