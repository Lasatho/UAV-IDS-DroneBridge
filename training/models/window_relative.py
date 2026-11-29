"""Window-relative levels (opt-in, data.window_relative; spec stored in model.<name>.window_relative).

Slowly varying level channels (position, altitude, pressure) are given relative to a common origin at the first
step of each window, for all sensors of the same quantity (GPS and EKF position share the EKF origin, so GPS - EKF
is kept), and rescaled by their spread within windows. The large-scale shift over the flight carries no information
for the dynamics inside a window but uses up the resolution: normalized over the whole flight, a position offset of
35 m is 0.09-0.22 sigma; relative to the window start (16 s) it is 1.5-1.9 sigma (Vault modellumbau_rssm_mtsjepa,
2026-11-11). Applied inside the model to every input window, so training, evaluation and on-board use agree.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

# member channel -> origin channel (value at the first step of the window)
PAIRS = (
    ("GPS_RAW_INT__lat", "GLOBAL_POSITION_INT__lat"), ("GLOBAL_POSITION_INT__lat", "GLOBAL_POSITION_INT__lat"),
    ("GPS_RAW_INT__lon", "GLOBAL_POSITION_INT__lon"), ("GLOBAL_POSITION_INT__lon", "GLOBAL_POSITION_INT__lon"),
    ("GPS_RAW_INT__alt", "GLOBAL_POSITION_INT__alt"), ("GLOBAL_POSITION_INT__alt", "GLOBAL_POSITION_INT__alt"),
    ("GLOBAL_POSITION_INT__relative_alt", "GLOBAL_POSITION_INT__relative_alt"),
    ("SCALED_PRESSURE__press_abs", "SCALED_PRESSURE__press_abs"),
)


class WindowRelative(nn.Module):
    """x[:, :, idx] <- a * x[:, :, idx] - b * x[:, 0, origin] + shift, on normalized windows (B, T, F)."""

    def __init__(self, spec: dict):
        super().__init__()
        self.register_buffer("idx", torch.tensor(spec["idx"], dtype=torch.long), persistent=False)
        self.register_buffer("origin", torch.tensor(spec["origin"], dtype=torch.long), persistent=False)
        for k in ("a", "b", "shift"):
            self.register_buffer(k, torch.tensor(spec[k], dtype=torch.float32), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        out[:, :, self.idx] = self.a * x[:, :, self.idx] - self.b * x[:, :1, self.origin] + self.shift
        return out


def build_spec(columns: list[str], mean: np.ndarray, std: np.ndarray, windows: np.ndarray, position_repr: str,
               exclude=()) -> dict:
    """Spec from normalizer statistics and a sample of normalized training windows (N, T, F).
    exclude (data.window_relative_exclude): member channels kept absolute, e.g. GLOBAL_POSITION_INT__relative_alt,
    so that one channel still carries the absolute height (Vault modellumbau_rssm_mtsjepa, 2026-11-13)."""
    exclude = set(exclude or ())
    unknown = exclude - {c for c, _ in PAIRS}
    if unknown:
        raise ValueError(f"window_relative_exclude: not window-relative channels {sorted(unknown)}")
    if any(o in exclude and c != o for c, o in PAIRS):
        raise ValueError("window_relative_exclude: an origin channel of other members cannot be excluded")
    if position_repr not in ("abs", "rel_start"):
        raise ValueError(f"window_relative needs position_repr abs or rel_start (linear levels), not {position_repr!r}")
    ci = {c: i for i, c in enumerate(columns)}
    spec = {"columns": [], "idx": [], "origin": [], "a": [], "b": [], "shift": [], "scale": []}
    for c, o in PAIRS:
        if c not in ci or o not in ci or c in exclude:
            continue
        i, j = ci[c], ci[o]
        y = (std[i] * windows[:, :, i] + mean[i]) - (std[j] * windows[:, :1, j] + mean[j])  # physical, rel. to origin
        s = float(y.std())
        if s < 1e-9:
            raise ValueError(f"window_relative: {c} constant within windows")
        spec["columns"].append(c); spec["idx"].append(i); spec["origin"].append(j)
        spec["a"].append(float(std[i] / s)); spec["b"].append(float(std[j] / s))
        spec["shift"].append(float((mean[i] - mean[j]) / s)); spec["scale"].append(s)
    return spec
