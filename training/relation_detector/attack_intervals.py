"""Attack interval and take-off time per attack mission in the time base of the score dumps (seconds from the first step
of the mission as loaded by data.load_mission, same as t_end), and the .npy cache of the attack missions for the data
settings of the given checkpoints. The epoch times of the phase labels are moved to the telemetry clock with the offset
of the network CSV of the same mission (pcap epoch time minus host_timestamp_ns, constant within a mission).
Take-off = first step with relative_alt >= 10 m (start rule S-A). No model, no score.
Checks per mission (exit 3 if one fails): completed in the manifest, attack type as in the label, attack inside the
recording, same time grid for all data settings, existing cache file equal to the freshly loaded mission.
usage: attack_intervals.py MANIFEST.csv OUT.json CHECKPOINT [CHECKPOINT ...] [--workers N] [--limit N per type/variant]"""
import argparse, collections, csv, json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, torch
T = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(T)); sys.path.insert(0, str(T.parent / "data"))
from data import load_mission
from data.dataset import _cache_dir, _source_key
from data.features import get_feature_columns
from pcap_commands_to_csv import _clock_offset_ns


def data_config(ckpt):
    dc = dict(torch.load(ckpt, map_location="cpu", weights_only=False)["config"]["data"])
    for k in ("dataset_dir", "telemetry_dir", "network_dir"):
        if dc.get(k): dc[k] = str((T / dc[k]).resolve())
    return dc


def settings(dc):
    """(load_mission arguments, columns, cache directory) as in data.dataset.build_datasets."""
    ax, po, hd = dc.get("time_axis", "sample"), dc.get("position_repr", "abs"), dc.get("heading_repr", "linear")
    fr = float(dc["resample_freq_hz"]); cols = get_feature_columns(dc["features"], hd)
    return (fr, dc["features"], Path(dc["network_dir"]), ax, po, hd), cols, _cache_dir(Path(dc["dataset_dir"]), fr, cols, ax, _source_key(dc), po, hd)


def one(job):
    row, dcs = job; mid = row["mission_id"]; dset = Path(dcs[0]["dataset_dir"]); lab = json.load(open(dset / "phase_labels" / f"{mid}.json")); err = []; t0 = None
    if row["status"] != "completed": err.append("not completed")
    if lab["attack_type"] != row["attack_type"]: err.append("attack type differs from the label")
    if lab.get("attack_start") is None or lab.get("attack_end") is None: return mid, None, err + ["no attack interval"]
    for dc in dcs:
        a, cols, cd = settings(dc); df = load_mission(Path(dc["telemetry_dir"]), mid, *a); t = df["t_ns"].to_numpy(np.int64); x = df.drop(columns=["t_ns"]).to_numpy(np.float32)
        if list(df.columns[1:]) != list(cols): err.append("columns")
        if t0 is not None and not np.array_equal(t, t0): err.append("time grids differ between the data settings")
        f = cd / f"{mid}.npy"
        if f.exists():
            if not np.array_equal(np.load(f), x): err.append(f"cache {cd.name} differs")
        else:
            cd.mkdir(parents=True, exist_ok=True); tmp = cd / f".{mid}.{os.getpid()}.tmp"
            with open(tmp, "wb") as fh: np.save(fh, x)
            os.replace(tmp, f)
        t0 = t; alt = x[:, cols.index("GLOBAL_POSITION_INT__relative_alt")]
    fr = float(dcs[0]["resample_freq_hz"]); off = _clock_offset_ns(Path(dcs[0]["network_dir"]) / f"{mid}_network.csv")
    s0, s1 = (int(round(lab[k] * 1e9)) - off for k in ("attack_start", "attack_end"))
    if not t0[0] < s0 < s1 or s0 > t0[-1]: err.append("attack outside the recording")
    up = np.flatnonzero(alt >= 10000.0)  # mm
    return mid, {"type": row["attack_type"], "variant": lab.get("attack_variant") or "", "a0": float(np.searchsorted(t0, s0) / fr), "a1": float(np.searchsorted(t0, s1) / fr),
                 "takeoff": float(up[0] / fr) if len(up) else None, "steps": len(t0), "offset_ns": off, "timed_out": bool(lab.get("timed_out"))}, err


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("manifest"); ap.add_argument("out"); ap.add_argument("ckpt", nargs="+")
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    dcs = []
    for c in a.ckpt:
        d = data_config(c)
        if settings(d)[2] not in [settings(e)[2] for e in dcs]: dcs.append(d)
    rows = [r for r in csv.DictReader(open(a.manifest)) if r["attack_type"] not in ("", "none")]
    if a.limit:
        n = collections.Counter(); keep = []
        for r in rows:
            v = json.load(open(Path(dcs[0]["dataset_dir"]) / "phase_labels" / f"{r['mission_id']}.json")).get("attack_variant"); n[r["attack_type"], v] += 1
            if n[r["attack_type"], v] <= a.limit: keep.append(r)
        rows = keep
    with Pool(a.workers) as p: R = p.map(one, [(r, dcs) for r in rows], chunksize=4)
    bad = {m: e for m, _, e in R if e}; I = {m: i for m, i, _ in R if i}
    print("missions", len(R), "| caches", [settings(d)[2].name for d in dcs], "| types", dict(collections.Counter(i["type"] for i in I.values())), "| without 10 m:", sum(i["takeoff"] is None for i in I.values()),
          "| clock offsets", {f"{o / 1e9:.0f}": n for o, n in collections.Counter(round(i["offset_ns"], -9) for i in I.values()).items()})
    if bad: print("CHECK FAIL", len(bad), dict(list(bad.items())[:10])); sys.exit(3)
    json.dump(I, open(a.out, "w")); print("ATTACK_INTERVALS_DONE", flush=True)
