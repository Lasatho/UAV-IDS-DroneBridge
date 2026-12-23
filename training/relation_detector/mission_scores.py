"""Mission-level score columns for the detector. Columns on all normal val/test missions and on synthetic 30 s segments
in normal test missions (12 disturbance types, 20 missions per type, strengths 1 and 2), window stride 32 steps, windows
ending >= 30 s; per window the mean |GLOBAL_POSITION_INT.vz|. Sources:
  TAG=CKPT              whole Hydra (Hydra.score_columns), exported Hydra branch (hydra_tools.branch_score_columns) or
                        base model (group scores, RSSM position split, consistency set GLOBAL_POSITION_INT+GPS_RAW_INT)
  TAG=HEAD.pt, TAG starting KOPF: relation head of head_fit.py, columns step/hidden of the heads all, H_out, Z_out,
                        computed from the error traces of the head branches
  BASE...=ckpt          no model: raw-channel comparison methods (baselines.py); the checkpoint only gives the data
                        config and the normalizer (needs scikit-learn on PYTHONPATH)
  --data-ck P           missions, normalizer and disturbances from this checkpoint config (whole Hydra)
  --limit N             only the first N missions per split and N per synthetic type (checks only)
  --attacks I.json      attack missions of attack_intervals.py instead of the normal val/test missions and synthetic
                        segments: split = attack type, extra fields a0, a1 (attack interval, s) and variant; needs the
                        cache written by attack_intervals.py
  --ref-dump P.pkl      with --attacks: dump of the same source on the normal missions (without --attacks); its columns
                        are recomputed on 3 val and 3 test missions and must agree (<= 1e-5), so that the calibration
                        on that dump applies to the attack scores
Check: on one val mission the columns from the mission path equal the columns on the dataset windows (<= 1e-5),
and every synthetic disturbance changes only its channels inside its segment (selftest).
usage: mission_scores.py TAG=CKPT OUT_DIR [--data-ck P] [--limit N] [--attacks I.json --ref-dump P.pkl]"""
import os, sys, json, pickle, time, numpy as np, torch
from pathlib import Path
T = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(T))
import hydra_tools as HT, tune_metric as TM
from data import build_window_index
from data.dataset import TelemetryWindowDataset, _cache_dir, _source_key, build_datasets
from data.features import get_feature_columns
from models import build_model
assert not torch.cuda.is_available(), "run with CUDA_VISIBLE_DEVICES="
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4"))); dev = torch.device("cpu")
tag, ckp = sys.argv[1].split("=", 1); out = Path(sys.argv[2]); STRIDE = 32; NMIS = 20; SCALES = [1.0, 2.0]
OPT = dict(zip(sys.argv[3::2], sys.argv[4::2])); DATA_CK = OPT.get("--data-ck", ""); LIMIT = int(OPT.get("--limit", 0)); KOPF = tag.startswith("KOPF"); BASE = tag.startswith("BASE")
ATT = json.load(open(OPT["--attacks"])) if "--attacks" in OPT else None; REFD = OPT.get("--ref-dump", "")
assert set(OPT) <= {"--data-ck", "--limit", "--attacks", "--ref-dump"} and (ATT is None) == (not REFD), "options (--attacks and --ref-dump only together)"
sys.path.insert(0, str(Path(__file__).resolve().parent)); import head_lib as DL
SETS = [["GLOBAL_POSITION_INT", "GPS_RAW_INT"]]
t00 = time.time(); ck = torch.load(ckp, map_location="cpu", weights_only=False)
if KOPF: hd = ck; ck = torch.load(DATA_CK, map_location="cpu", weights_only=False)
cfg = ck["config"]; dcfg = torch.load(DATA_CK, map_location="cpu", weights_only=False)["config"] if DATA_CK else cfg; dc = dict(dcfg["data"])
for k in ("dataset_dir", "telemetry_dir", "network_dir", "mission_manifest", "split_file"):
    if dc.get(k): dc[k] = str((T / dc[k]).resolve())
ds, norm = build_datasets(dc)
if ATT is not None:  # attack missions as a further split with the normalizer of the training missions
    cdir = _cache_dir(Path(dc["dataset_dir"]), float(dc["resample_freq_hz"]), get_feature_columns(dc["features"], dc.get("heading_repr", "linear")), dc.get("time_axis", "sample"),
                      _source_key(dc), dc.get("position_repr", "abs"), dc.get("heading_repr", "linear")); amis = sorted(ATT)
    ds = {**ds, "attack": TelemetryWindowDataset([np.load(cdir / f"{k}.npy", mmap_mode="r") for k in amis], amis, int(dc["window_length"]), int(dc["window_stride"]), norm)}
ds, norm = HT.select_columns(dcfg, ds, norm)
L, fr = int(dc["window_length"]), float(dc["resample_freq_hz"]); cols = list(norm.columns); names, groups = TM.channel_groups(cols)
name = "kopf" if KOPF else "base" if BASE else cfg["model"]["name"]; HY = name == "hydra"; BR = not (KOPF or BASE) and HT.is_branch(cfg)
if KOPF:
    HB = []
    for sp in hd["ck"]:
        ckb = torch.load(sp.split("=", 1)[1], map_location="cpu", weights_only=False); cb = ckb["config"]; nb = cb["model"]["name"]
        selb = [cols.index(c_) for c_ in cb["columns"]]; nmb, grb = TM.channel_groups(cb["columns"])
        mb = build_model(nb, num_features=len(selb), window_length=int(cb["data"]["window_length"]), model_cfg=cb["model"][nb]); mb.load_state_dict(ckb["model"]); mb.eval()
        HB.append((mb, nb, selb, nmb, grb, list(cb["hydra_targets"])))
    HS = {f"{pp}/{hn}": DL.head_score(hd["heads"][f"{pp}/{hn}"]) for hn in ("all", "H_out", "Z_out") for pp in ("step", "hidden")}
elif BASE: import baselines as BL; bl = BL.Baselines(ds["train"], norm, L, fr, STRIDE)
elif HY: m = HT._hydra_from_cfg(cfg)
elif BR: m = build_model(name, num_features=len(cfg["columns"]), window_length=L, model_cfg=cfg["model"][name])
else: m = build_model(name, num_features=len(cols), window_length=L, model_cfg=cfg["model"][name])
if not (KOPF or BASE): m.load_state_dict(ck["model"]); m.eval()


@torch.no_grad()
def gscores(m, name, X, groups, bs=64, hk=()):
    """(B, G + S) group window scores and the set scores."""
    out = []
    for i in range(0, len(X), bs):
        w = torch.from_numpy(X[i:i + bs]).to(dev)
        if name == "rssm":
            if hasattr(m, "element_scores"):
                e = m.element_scores(w)[:, m.score_burn_in:].mean(1)
            else:
                o = m._rollout(w, use_posterior=False); e = ((o["recon_prior"] - o["x"]) ** 2)[:, m.score_burn_in:].mean(1)
            cs = [e[:, ix].mean(1) for ix in groups]
            if SETS: cs += list(m.set_scores(w, SETS).T)
            out.append(torch.stack(cs, 1).float().cpu())
        else:
            B = w.shape[0]; cols = []
            for g in range(m.n_groups):
                mk = torch.zeros(m.num_patches, m.n_groups, dtype=torch.bool, device=dev); mk[:, g] = True
                mk = mk.unsqueeze(0).expand(B, -1, -1)
                if getattr(m, "context_only", False) and bool(m.ctx_only[g]):
                    if getattr(m, "self_head_on", False):
                        allp = torch.zeros_like(mk); allp[:, m.self_context:, g] = True
                        sc, v = m.step1_terms(w, allp, *m._token_errors_pred(w, torch.zeros_like(mk)))[:2]
                        cols.append((sc[..., g] * v[..., g]).sum(1) / v[..., g].sum(1).clamp(min=1)); continue
                    cols.append(torch.full((B,), float("nan"), device=dev)); continue
                if hasattr(m, "token_scores"):
                    sc, v = m.token_scores(w, mk); e = sc
                else:
                    e = m.token_errors(w, mk)
                cols.append(((e * mk).sum((1, 2)) / mk.sum((1, 2))))
            if SETS: cols += list(m.set_scores(w, SETS).T)
            if hk:
                hs = m.head_scores(w); cols += [hs[k] for k in hk]
            out.append(torch.stack(cols, 1).float().cpu())
    return torch.cat(out).numpy()


if KOPF:
    CN = list(HS)
    def SC(X):
        out = []
        for i in range(0, len(X), 256):
            trs = [DL.traces(mb, nb, np.ascontiguousarray(X[i:i + 256][:, :, selb]), nmb, grb, tg) for (mb, nb, selb, nmb, grb, tg) in HB]
            st = {pp: DL.stats(DL.joint(trs, pp)[0]) for pp in ("step", "hidden")}; out.append(np.stack([HS[k_](st[k_.split("/")[0]]) for k_ in CN], 1))
        return np.concatenate(out).astype(np.float32)
elif BASE: CN, SC = bl.names, bl.window_scores
elif BR:
    CN = list(HT.branch_column_names(cfg, m)); SUB = [cols.index(c) for c in cfg["columns"]]
    @torch.no_grad()
    def SC(X): return np.concatenate([HT.branch_score_columns(cfg, m, torch.from_numpy(np.ascontiguousarray(X[i:i + 64][:, :, SUB]))).float().numpy() for i in range(0, len(X), 64)])
elif HY:
    CN = list(m.column_names())
    @torch.no_grad()
    def SC(X): return np.concatenate([m.score_columns(torch.from_numpy(np.ascontiguousarray(X[i:i + 64]))).float().numpy() for i in range(0, len(X), 64)])
else:
    gn = names if name == "rssm" else list(m.group_names); gi = [groups[names.index(g)] for g in gn]
    if name == "rssm":  # position split of the RSSM groups
        POSC = {"GPS_RAW_INT": ("lat", "lon", "alt"), "GLOBAL_POSITION_INT": ("lat", "lon", "alt", "relative_alt")}; gn2, gi2 = [], []
        for g, ix in zip(gn, gi):
            if g in POSC:
                pos = [i for i in ix if cols[i].split("__")[1] in POSC[g]]; gn2 += [g + ":pos", g + ":rest"]; gi2 += [pos, [i for i in ix if i not in pos]]
            else: gn2.append(g); gi2.append(ix)
        gn, gi = gn2, gi2
    CN = gn + ["+".join(c) for c in SETS]
    def SC(X): return gscores(m, name, np.ascontiguousarray(X, dtype=np.float32), gi)
CVZ = cols.index("GLOBAL_POSITION_INT__vz")


def starts(n):
    st = build_window_index([n], L, STRIDE)[:, 1].astype(np.int64) if n >= L else np.zeros(0, np.int64)
    return st[(st + L - 1) / fr >= 30]


dv = ds["val"]; ix = dv.index; j0 = int(ix[0, 0]); rows = np.where(ix[:, 0] == j0)[0][:64]
xn = norm(np.asarray(dv.missions[j0], np.float32))
A = SC(np.stack([dv[int(i)].numpy() for i in rows]).astype(np.float32)); Bm = SC(np.stack([xn[int(ix[i, 1]):int(ix[i, 1]) + L] for i in rows]).astype(np.float32))
diff = float(np.nanmax(np.abs(A - Bm))); print(tag, "TOOLTEST mission path vs dataset windows: max diff", diff, "windows", len(rows), flush=True)
if not diff <= 1e-5: sys.exit(3)
Wtr = TM.sample_windows(ds["train"], 1024, seed=0); Str = SC(Wtr); vtr = np.abs(norm.inverse(Wtr)[:, :, CVZ]).mean(1); M = {}


def add(key, split, x, extra=None):
    st = starts(len(x))
    if not len(st): return
    x = np.asarray(x, np.float32); xn = norm(x)
    d = {"split": split, "t_end": ((st + L - 1) / fr).astype(np.float32), "cols": SC(np.stack([xn[s:s + L] for s in st])),
         "vz": np.array([np.abs(x[s:s + L, CVZ]).mean() for s in st], np.float32)}
    if BASE: d["cols"][:, bl.cusum_cols] = bl.cusum_scores(xn, x, st + L - 1)  # needs the whole mission, NaN in window_scores
    if extra: d.update(extra)
    M[key] = d


if ATT is not None:
    rd = pickle.load(open(REFD, "rb")); dev_ = 0.0
    if rd["meta"]["columns"] != CN or rd["meta"]["L"] != L or rd["meta"]["stride"] != STRIDE: print("REF FAIL columns or windows"); sys.exit(3)
    for split in ("val", "test"):
        for j in range(3):
            k = f"{split}:{ds[split].mission_ids[j]}"; add(k, split, ds[split].missions[j]); q = M.pop(k); e = rd["missions"][k]
            if not np.array_equal(q["t_end"], e["t_end"]) or not np.array_equal(np.isnan(q["cols"]), np.isnan(e["cols"])): print("REF FAIL", k); sys.exit(3)
            dev_ = max(dev_, float(np.nanmax(np.abs(q["cols"] - e["cols"]))))
    print(tag, "TOOLTEST columns on normal missions vs reference dump: max diff", dev_, flush=True)
    if not dev_ <= 1e-5: sys.exit(3)
    dd = ds["attack"]
    for c, j in enumerate(range(len(dd.missions))):
        k = dd.mission_ids[j]; i = ATT[k]
        if len(dd.missions[j]) != i["steps"]: print("ATTACK FAIL length", k); sys.exit(3)
        add(f"{i['type']}:{k}", i["type"], dd.missions[j], {"a0": i["a0"], "a1": i["a1"], "variant": i["variant"]})
        if c % 200 == 0: print(tag, "attack", c, f"{time.time() - t00:.0f} s", flush=True)
    bad = [k for k, d in M.items() if not np.array_equal(np.isfinite(d["cols"]).all(0), np.isfinite(Str).all(0) | (np.isin(np.arange(len(CN)), bl.cusum_cols) if BASE else False))]
    meta = {"tag": tag, "ck": ckp, "data_ck": DATA_CK, "ref_dump": REFD, "attacks": OPT["--attacks"], "model": name, "hydra": HY, "columns": CN, "train_cols": Str, "train_vz": vtr, "stride": STRIDE,
            "L": L, "freq": fr, "tooltest": diff, "tooltest_ref": dev_, "not_scored": sorted(set(ATT) - {k.split(":", 1)[1] for k in M}), "nonfinite": bad, "sec": time.time() - t00}
    out.mkdir(parents=True, exist_ok=True); pickle.dump({"meta": meta, "missions": M}, open(out / f"{tag}.pkl", "wb"))
    print(tag, "written", len(M), "attack missions, not scored (shorter than a window)", len(meta["not_scored"]), "nonfinite", len(bad), f"{meta['sec']:.0f} s ATTACK_SCORES_DONE", flush=True); sys.exit(0)

for split in ("val", "test"):
    dd = ds[split]
    for c, j in enumerate(range(len(dd.missions) if not LIMIT else min(LIMIT, len(dd.missions)))):
        add(f"{split}:{dd.mission_ids[j]}", split, dd.missions[j])
        if c % 50 == 0: print(tag, split, c, f"{time.time() - t00:.0f} s", flush=True)

# --- synthetic segments
colsF = list(norm.columns); COLS = colsF; GNF, GIXF = TM.channel_groups(colsF); gi_ = {g: GIXF[GNF.index(g)] for g in GNF}
POS = gi_["GLOBAL_POSITION_INT"] + gi_["GPS_RAW_INT"]; LAT = COLS.index("GPS_RAW_INT__lat")
rng0 = np.random.default_rng(0); pick = rng0.permutation(len(ds["train"].missions))[:200]; d1 = d2 = 0.0; dn = 0
for j in pick:
    d = np.diff(norm(np.asarray(ds["train"].missions[j], np.float32)), axis=0).astype(np.float64); d1 = d1 + d.sum(0); d2 = d2 + (d ** 2).sum(0); dn += len(d)
SDS = np.sqrt(np.maximum(d2 / dn - (d1 / dn) ** 2, 1e-12)).astype(np.float32)
SYN = ["imu_offset3", "imu_drift3", "imu_freeze", "imu_noise3", "imu_delay4", "servo_offset3", "servo_freeze", "servo_delay4",
       "pos_swap", "pos_shift4", "gps_offset20", "gps_drift1.1"]
NOSCALE = ("imu_freeze", "servo_freeze", "pos_swap")
SEG = int(round(30 * fr)); test = ds["test"]; ok = [j for j in range(len(test.missions)) if len(test.missions[j]) >= int(110 * fr)]
GI_INJ = gi_  # inject() uses the channel-group dict as gi (gi itself is the score grouping here)


def inject(x, typ, s0, donor, f=1.0):
    """x raw mission (T, F) -> disturbed raw copy; segment [s0, s0 + SEG); f = strength factor."""
    gi = GI_INJ
    xr = np.asarray(x, np.float32).copy(); s1 = s0 + SEG
    if typ.startswith("gps_"):
        if typ == "gps_offset20": xr[s0:s1, LAT] += 20.0 * f
        else: xr[s0:s1, LAT] += 1.1 * f * np.arange(SEG, dtype=np.float32) / fr
        return xr
    if typ == "pos_swap":   # dynamics of another mission, attached to the last value before the segment (no jump)
        for c in POS:
            if COLS[c].endswith(("_sin", "_cos")): xr[s0:s1, c] = donor[:, c]
            else: xr[s0:s1, c] = donor[:, c] - donor[0, c] + xr[s0 - 1, c]
        return xr
    if typ == "pos_shift4":
        d = max(1, int(round(4 * f))); xr[s0:s1, POS] = np.asarray(x, np.float32)[s0 - d:s1 - d, POS]; return xr
    grp, kd = typ.split("_", 1); ch = np.asarray(gi["RAW_IMU" if grp == "imu" else "SERVO_OUTPUT_RAW"])
    xn = norm(xr); mm = float("".join(c for c in kd if c.isdigit() or c == ".") or 0) * f
    if kd.startswith("offset"): xn[s0:s1, ch] += mm
    elif kd.startswith("drift"): xn[s0:s1, ch] += np.linspace(0, mm, SEG, dtype=np.float32)[:, None]
    elif kd == "freeze": xn[s0:s1, ch] = xn[s0 - 1:s0, ch]
    elif kd.startswith("noise"): xn[s0:s1, ch] += np.random.default_rng(s0).standard_normal((SEG, len(ch))).astype(np.float32) * mm * SDS[ch]
    elif kd.startswith("delay"): d = max(1, int(round(mm))); xn[s0:s1, ch] = xn[s0 - d:s1 - d, ch]
    else: raise ValueError(typ)
    xr[s0:s1, ch] = norm.inverse(xn)[s0:s1, ch]                  # write back only the segment and the channels
    return xr


def selftest():
    """Every disturbance changes only its channels inside the segment; gps_offset20 is exactly +20 m in lat."""
    gi = GI_INJ
    x = np.asarray(test.missions[ok[0]], np.float32); s0 = int(60 * fr); k = ok[1]; donor = np.asarray(test.missions[k], np.float32)[:SEG]
    res = {}
    for typ in SYN:
        y = inject(x, typ, s0, donor); d = np.abs(y - x); out = d.copy(); out[s0:s0 + SEG] = 0
        if typ.startswith("gps_"): chs = [LAT]
        elif typ.startswith("pos_"): chs = POS
        else: chs = gi["RAW_IMU" if typ.startswith("imu") else "SERVO_OUTPUT_RAW"]
        other = d[s0:s0 + SEG].copy(); other[:, chs] = 0
        res[typ] = (float(out.max()), float(other.max()), float(d[s0:s0 + SEG][:, chs].max()))
    g = inject(x, "gps_offset20", s0, None)[s0:s0 + SEG, LAT] - x[s0:s0 + SEG, LAT]
    ok_ = all(v[0] == 0 and v[1] == 0 and v[2] > 0 for v in res.values()) and np.allclose(g, 20.0, atol=1e-3)
    print("selftest", "OK" if ok_ else "FAIL", {k: tuple(round(u, 4) for u in v) for k, v in res.items()}, flush=True)
    return ok_


assert dc.get("position_repr") == "rel_start", "gps offsets in metres need position_repr rel_start"
if not selftest(): sys.exit(2)
n0 = len(M)
for t_i, typ in enumerate(SYN):
    rng = np.random.default_rng(100 + t_i); sel = [ok[i] for i in rng.permutation(len(ok))[:NMIS]]
    if LIMIT: sel = sel[:LIMIT]  # prefix of the same draw; the rng stream below stays the same for the kept missions
    for c, j in enumerate(sel):
        x = np.asarray(test.missions[j], np.float32); s0 = int(rng.integers(int(40 * fr), len(x) - int(40 * fr) - SEG))
        donor = None
        if typ == "pos_swap":
            k = ok[int(rng.integers(len(ok)))]
            while k == j: k = ok[int(rng.integers(len(ok)))]
            dx = np.asarray(test.missions[k], np.float32); d0_ = int(rng.integers(0, len(dx) - SEG)); donor = dx[d0_:d0_ + SEG]
        for f in (SCALES if typ not in NOSCALE else [1.0]):
            add(f"{typ}@{f:g}:{test.mission_ids[j]}", f"{typ}@{f:g}", inject(x, typ, s0, donor, f), {"a0": float(s0 / fr), "a1": float((s0 + SEG - 1) / fr)})
    print(tag, typ, len(M) - n0, f"{time.time() - t00:.0f} s", flush=True)
meta = {"tag": tag, "ck": ckp, "data_ck": DATA_CK, "limit": LIMIT, "model": name, "hydra": HY, "columns": CN, "train_cols": Str, "train_vz": vtr, "stride": STRIDE, "L": L, "freq": fr,
        "tooltest": diff, "synthetic": sorted({v["split"] for v in M.values() if v["split"] not in ("val", "test")}), "syn_scales": SCALES,
        "syn_n": NMIS, "sec": time.time() - t00}
out.mkdir(parents=True, exist_ok=True); pickle.dump({"meta": meta, "missions": M}, open(out / f"{tag}.pkl", "wb"))
print(tag, "written", len(M), "missions", f"{meta['sec']:.0f} s P5_MISSION_DONE", flush=True)
