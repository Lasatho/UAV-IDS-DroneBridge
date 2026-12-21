"""Detector on the mission level (stage mgpd0): branch score = max of the robustly normalized columns of the branch
(median/IQR on the train windows of the own model; for the relation head on its T2 calibration windows); a variant is a
list of branches, mgpd0 with Bonferroni over its branches; start rule S-A (detector4.cut_start, take-off json), no
length correction. Halves A/B from all val missions; threshold on half B for 5 % false alarms per mission; false alarm
on normal test; strict detection = alarm inside the disturbed segment. Comparison of each variant against V0: false
alarm difference <= 2.5 percentage points and strict detection per class (imu, servo, pos) >= V0 - 0.05 (point value;
paired bootstrap over (type, mission) clusters, 200 draws, reported); band 2.5-7.5 % reported.
Checks (exit 3 before any result is written):
  T2 (optional, --p5-ref FILE --t2 pkl=family|seed ...) all columns, no cut: reference H0 reproduced
  T3 all columns, S-A: equal to detector4.run(..., length="mission") on the first pickle of the spec
  T4 pickles merged in one entry have equal keys, splits, window ends and segment bounds.
spec: [{"family", "seed", "branches": {name: [pkl, [cols]] | [pkl, [cols], norm.npz]}, "variants": {"V0": [names], ...}}]
usage: mission_eval.py spec.json takeoff.json out.json [--p5-ref FILE --t2 pkl=family|seed ...]"""
import sys, json, pickle, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); import detector as D, detector2 as D2, detector3 as D3, detector4 as D4
CLS = {"imu": ("imu_",), "servo": ("servo_",), "pos": ("pos_", "gps_")}; NB = 200; BRS = ("pos", "imu", "servo")
SPEC = json.load(open(sys.argv[1])); TK = json.load(open(sys.argv[2])); OUT = Path(sys.argv[3]); T2 = sys.argv[sys.argv.index("--t2") + 1:] if "--t2" in sys.argv else []
P5REF = sys.argv[sys.argv.index("--p5-ref") + 1] if "--p5-ref" in sys.argv else ""
if "--p5-ref" in sys.argv and "--t2" in sys.argv: assert sys.argv.index("--p5-ref") < sys.argv.index("--t2"), "--p5-ref before --t2"
_cache = {}
def load(p):
    if p not in _cache: _cache[p] = pickle.load(open(p, "rb"))
    return _cache[p]


def evaluate(M, fam, keys):
    val = [k for k in keys if keys[k] == "val"]; A, B = D.split_val(val); A = [k for k in A if k in M]
    calM = D3.mission_max(M, A, lambda d: d[fam]); cal = D3.calibrator(calM, "mgpd0")
    Z = {k: D.combine(cal.pvals(d[fam])) for k, d in M.items()}; mx = lambda k: Z[k].max() if k in Z else -np.inf
    h = float(np.quantile([mx(k) for k in B], 0.95)); te = [k for k in keys if keys[k] == "test"]
    r = {"h": h, "fa_val": float(np.mean([mx(k) > h for k in B])), "fa_test": float(np.mean([mx(k) > h for k in te])), "n_test": len(te),
         "strict": {}, "det": {}, "observable": {}}
    for k, sp in keys.items():
        if sp in ("val", "test"): continue
        if k not in M: r["strict"][k] = r["det"][k] = r["observable"][k] = False; continue
        d = M[k]; al = D2._max_alarms(Z[k], h); ta = d["t_end"][al] if len(al) else np.zeros(0)
        r["observable"][k] = bool(np.any((d["t_end"] >= d["a0"]) & (d["t_end"] <= d["a1"])))
        r["strict"][k] = bool(np.any((ta >= d["a0"]) & (ta <= d["a1"]))); r["det"][k] = bool(np.any((ta >= d["a0"]) & (ta <= d["a1"] + 16.0)))
    return r


def base_missions(d0, fams):
    return {k: {"split": d["split"], "t_end": d["t_end"], "a0": d.get("a0"), "a1": d.get("a1"), **{f: x[k] for f, x in fams.items()}} for k, d in d0["missions"].items()}


def all_cols(d0):
    keep = [i for i, a in enumerate(np.isnan(d0["meta"]["train_cols"]).all(0)) if not a]
    return {k: d["cols"][:, keep].astype(np.float64) for k, d in d0["missions"].items()}


def branch(d0, cols, normnpz=None):
    names = list(d0["meta"]["columns"]); ix = [names.index(c) for c in cols]; tr = d0["meta"]["train_cols"][:, ix].astype(np.float64)
    if normnpz:  # head: median/IQR on its T2 calibration windows (npz with names and cal, same column names)
        z = np.load(normnpz); nz = [str(x) for x in z["names"]]; tr = z["cal"][:, [nz.index(c) for c in cols]].astype(np.float64)
    med = np.median(tr, 0); iqr = np.maximum(np.percentile(tr, 75, 0) - np.percentile(tr, 25, 0), 1e-12)
    return {k: ((d["cols"][:, ix].astype(np.float64) - med) / iqr).max(1) for k, d in d0["missions"].items()}


def cls_keys(keys, cl, scale=None):
    return sorted(k for k, sp in keys.items() if sp not in ("val", "test") and k.split("@")[0].startswith(CLS[cl]) and (scale is None or k.split("@")[1].split(":")[0] == scale))


def fail(msg):
    print("TOOLTEST FAIL", msg, flush=True); sys.exit(3)


# ---- T2: all columns, no cut, against the reference
if T2:
    P5 = json.load(open(P5REF))["summary"]; dev = 0.0
    for spec in T2:
        p, fs = spec.split("="); d0 = load(p); keys = {k: d["split"] for k, d in d0["missions"].items()}
        r = evaluate(base_missions(d0, {"ALL": all_cols(d0)}), "ALL", keys); ref = P5[fs]
        dev = max(dev, abs(r["fa_test"] - ref["fa_test"]["H0"]), *[abs(np.mean([r["strict"][k] for k in cls_keys(keys, cl)]) - ref["strict"]["H0"][cl]) for cl in CLS])
        print("T2", fs, "fa_test", r["fa_test"], ref["fa_test"]["H0"], flush=True)
    print("T2 max dev", dev, flush=True)
    if dev > 0: fail("T2")
    if not SPEC: sys.exit(0)

res = {"spec": SPEC, "rule": "mgpd0, Bonferroni over branches, S-A", "runs": {}}
for n_it, it in enumerate(SPEC):
    srcs = {b: (load(v[0]), v[1], (v[2] if len(v) > 2 else None)) for b, v in it["branches"].items()}; d0 = srcs["pos"][0]
    keys = {k: d["split"] for k, d in d0["missions"].items()}
    # ---- T4: merged pickles agree
    for b, (d1, _, _) in srcs.items():
        if d1 is d0: continue
        if set(d1["missions"]) != set(d0["missions"]): fail(f"T4 keys {it['family']} {it['seed']} {b}")
        for k, d in d0["missions"].items():
            e = d1["missions"][k]
            if e["split"] != d["split"] or not np.array_equal(e["t_end"], d["t_end"]) or e.get("a0") != d.get("a0") or e.get("a1") != d.get("a1"): fail(f"T4 {k} {b}")
    L_s = (d0["meta"]["L"] - 1) / d0["meta"]["freq"]
    # ---- T3: all columns + S-A against detector4.run (first entry only)
    if n_it == 0:
        MA = base_missions(d0, {"ALL": all_cols(d0)}); syn = tuple(d0["meta"]["synthetic"])
        ref = D4.run(MA, "ALL", takeoff=TK, L_s=L_s, length="mission", types=syn)["max"]; MC = D4.cut_start(MA, TK, L_s); r = evaluate(MC, "ALL", keys)
        val_drop = sum(1 for k, sp in keys.items() if sp == "val" and k not in MC)
        dev = max(abs(r["h"] - ref["h"]), abs(r["fa_val"] - ref["fa_val"]), abs(r["fa_test"] - ref["fa_test"]))
        for t in syn:
            ks = [k for k in MC if keys[k] == t]
            if ks: dev = max(dev, abs(np.mean([r["strict"][k] for k in ks]) - ref[t]["strict"]))
        res["T3"] = {"dev": dev, "val_dropped": val_drop}; print("T3 S-A vs detector4.run max dev", dev, "val missions dropped", val_drop, flush=True)
        if dev > 0: fail("T3")
    fams = {f"only_{b}": {k: x[:, None] for k, x in branch(d1, cols, nz).items()} for b, (d1, cols, nz) in srcs.items()}
    VAR = it["variants"]
    for v, bl in VAR.items(): fams[v] = {k: np.concatenate([fams[f"only_{b}"][k] for b in bl], 1) for k in keys}
    M = D4.cut_start(base_missions(d0, fams), TK, L_s); o = {"variants": {f: evaluate(M, f, keys) for f in fams}}
    dropped = {sp: sum(1 for k, s_ in keys.items() if k not in M and (s_ == sp if sp in ("val", "test") else s_ not in ("val", "test"))) for sp in ("val", "test", "syn")}
    syn = sorted({sp for sp in keys.values() if sp not in ("val", "test")})
    s = {"fa_test": {f: r["fa_test"] for f, r in o["variants"].items()}, "fa_val": {f: r["fa_val"] for f, r in o["variants"].items()}, "dropped_missions": dropped,
         "band_2.5_7.5": {v: 0.025 <= o["variants"][v]["fa_test"] <= 0.075 for v in VAR}, "n_types": len(syn),
         "strict_types": {v: {t: float(np.mean([o["variants"][v]["strict"][k] for k in keys if keys[k] == t])) for t in syn} for v in VAR}}
    s["strict_mean12"] = {v: float(np.mean(list(s["strict_types"][v].values()))) for v in VAR}; s["K4"] = {}
    for v in VAR:
        if v == "V0": continue
        S, R = o["variants"][v], o["variants"]["V0"]; rng = np.random.default_rng(0); kk = {"fa_diff_pp": 100 * (S["fa_test"] - R["fa_test"]), "classes": {}}
        for cl in ("imu", "servo", "pos"):
            ks = cls_keys(keys, cl); a = {k: float(S["strict"][k]) - float(R["strict"][k]) for k in ks}
            cu = sorted({(k.split("@")[0], k.split(":", 1)[1]) for k in ks}); ci = {c: [k for k in ks if (k.split("@")[0], k.split(":", 1)[1]) == c] for c in cu}
            bd = [np.mean([a[k] for i in rng.integers(0, len(cu), len(cu)) for k in ci[cu[i]]]) for _ in range(NB)]; lo, hi = np.percentile(bd, [2.5, 97.5])
            kk["classes"][cl] = {"strict_v": float(np.mean([S["strict"][k] for k in ks])), "strict_V0": float(np.mean([R["strict"][k] for k in ks])),
                                 "diff": float(np.mean(list(a.values()))), "lo": float(lo), "hi": float(hi), "n": len(ks), "ok": float(np.mean(list(a.values()))) >= -0.05}
        kk["ok"] = kk["fa_diff_pp"] <= 2.5 and all(c["ok"] for c in kk["classes"].values()); s["K4"][v] = kk
    res["runs"][f"{it['family']}|{it['seed']}"] = {"summary": s, "variants": {f: {x: v_ for x, v_ in r.items() if x in ("h", "fa_val", "fa_test", "n_test")} for f, r in o["variants"].items()}}
    print(it["family"], it["seed"], json.dumps({"fa_test": {v: s["fa_test"][v] for v in VAR}, "K4": {v: k_["ok"] for v, k_ in s["K4"].items()},
          "classes": {v: {c: (round(x["strict_v"], 3), round(x["strict_V0"], 3)) for c, x in k_["classes"].items()} for v, k_ in s["K4"].items()}}), flush=True)
fam = {}
for key, r in res["runs"].items(): fam.setdefault(key.split("|")[0], []).append(r["summary"])
res["verdict"] = {f: {"n_seeds": len(v), "K4_all": {c: all(x["K4"][c]["ok"] for x in v) for c in v[0]["K4"]}} for f, v in fam.items()}
json.dump(res, open(OUT, "w"), indent=1, default=float); print("DET_MISSION_DONE", json.dumps(res["verdict"]), flush=True)
