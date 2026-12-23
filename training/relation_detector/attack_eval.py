"""Attack evaluation of the frozen detectors and of the comparison methods on one common stage (Vault fahrplan 10.10).
Per detector: branch scores -> start rule S-A -> mgpd0 per branch on half A of normal val -> z = -log10 min(1, G min p)
-> threshold h on half B (5 % of the missions). Every comparison method uses one branch per message group.
Per attack type / variant / seed (denominator = all missions of the interval file, missions without a scored window
count as missed): new alarm in [a0, a1] (strict, main value), alarm up to 16 s after the end (not gnss_spoofing), delay,
pre-alarm, alarm already running at a0, share of missions with a window in the attack, all of it also at the threshold
with 5 % measured false alarms on normal test (h5); window AUC and AUC-PR of the windows in the attack against normal
test with a window-level score (-log10 min p, p per branch on the windows of half A, Pareto tail); mission bootstrap.
Checks before anything is written (exit 3): h and false alarms equal the frozen reference; the synthetic segments sent
through the attack path give the frozen strict detection; every attack mission has a take-off time; train columns of the
attack dumps equal the normal dumps.
usage: attack_eval.py SPEC.json TAKEOFF.json REF.json OUT.json [--attacks INTERVALS.json SCORES_DIR] [--base NORMAL.pkl]
without --attacks only the checks and the results on the synthetic segments (comparison methods included) are computed."""
import json, pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import detector as D, detector2 as D2, detector3 as D3, detector4 as D4
FROZEN = {"Detektor-RSSM": "V1", "Detektor-MTS-JEPA": "V2"}; REACH = 16.0; NB = 2000; L_S = 15.75
BASE = {"zmax": ("zmax/",), "dzmax": ("dzmax/",), "zmax+dzmax": ("zmax/", "dzmax/"), "iforest": ("iforest",), "gps_ekf": ("gps_ekf",),
        **{f"cusum_{k}{p}": (f"cusum_{k}{p}/",) for p in ("90", "97.5") for k in ("lvl", "step")}}


def fail(m): print("TOOLTEST FAIL", m, flush=True); sys.exit(3)


def branch(dn, cols, nz=None, d=None):
    """Branch score of the missions of dump d (default: the normal dump dn), normalized with the normal dump, as mission_eval."""
    names = list(dn["meta"]["columns"]); ix = [names.index(c) for c in cols]; tr = dn["meta"]["train_cols"][:, ix].astype(np.float64)
    if nz: z = np.load(nz); n = [str(x) for x in z["names"]]; tr = z["cal"][:, [n.index(c) for c in cols]].astype(np.float64)
    med = np.median(tr, 0); iqr = np.maximum(np.percentile(tr, 75, 0) - np.percentile(tr, 25, 0), 1e-12)
    return {k: ((m["cols"][:, ix].astype(np.float64) - med) / iqr).max(1) for k, m in (d or dn)["missions"].items()}


def join(d0, br):
    return {k: {"split": d["split"], "t_end": d["t_end"], "a0": d.get("a0"), "a1": d.get("a1"), "g": np.stack([b[k] for b in br], 1)} for k, d in d0["missions"].items()}


def average_precision(neg, pos):
    s = np.r_[neg, pos]; y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]; o = np.argsort(-s, kind="stable"); s, y = s[o], y[o]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]; tp = np.cumsum(y)[last]
    return float(np.sum(np.diff(np.r_[0, tp]) / len(pos) * tp / (last + 1)))


class Stage:
    """Calibration and thresholds on the normal missions; keys0: missions before the start cut."""
    def __init__(self, M0, TK):
        self.M = M = D4.cut_start({k: d for k, d in M0.items() if d["split"] in ("val", "test")}, TK, L_S); A, B = D.split_val([k for k, d in M0.items() if d["split"] == "val"])
        A = [k for k in A if k in M]; self.cal = D3.calibrator(D3.mission_max(M, A, lambda d: d["g"]), "mgpd0"); te = [k for k, d in M0.items() if d["split"] == "test"]
        mx = lambda k: self.z(M[k]["g"]).max() if k in M else -np.inf; b, t = np.array([mx(k) for k in B]), np.array([mx(k) for k in te])
        self.h = float(np.quantile(b, 0.95)); self.h5 = float(np.quantile(t, 0.95)); self.fa_val, self.fa_test, self.fa_test5 = (float(np.mean(v)) for v in (b > self.h, t > self.h, t > self.h5))
        self.wcal = D2.CalibratorGPD(np.concatenate([M[k]["g"] for k in A]), q=0.99, xi_min=0.0); self.wneg = np.concatenate([self.w(M[k]["g"]) for k in te if k in M])

    def z(self, g): return D.combine(self.cal.pvals(g))
    def w(self, g): return -np.log10(self.wcal.pvals(g).min(1))


def rules(t, z, a0, a1, h, reach):
    """Mission outcome from the window series z at threshold h: (strict, reach, delay, pre-alarm, alarm running at a0, alarm only after)."""
    ta = t[D2._max_alarms(z, h)] if len(z) else np.zeros(0); hit = ta[(ta >= a0) & (ta <= a1)]; before = np.flatnonzero(t < a0)
    ext = bool(np.any((ta >= a0) & (ta <= a1 + reach)))
    return bool(len(hit)), ext, float(hit[0] - a0) if len(hit) else np.nan, bool(np.any(ta < a0)), bool(len(before) and z[before[-1]] > h), bool(np.any(ta > a1) and not len(hit))


def outcomes(st, MA, ref, TKA):
    """ref: {key: {"type", "variant", "a0", "a1"}} = all missions of the denominator."""
    C = D4.cut_start(MA, TKA, L_S); R = {}
    for k, i in ref.items():
        d = C.get(k); t = d["t_end"] if d else np.zeros(0); z = st.z(d["g"]) if d else np.zeros(0); reach = 0.0 if i["type"] == "gnss_spoofing" else REACH; m = (t >= i["a0"]) & (t <= i["a1"])
        R[k] = {"obs": bool(m.any()), "f": rules(t, z, i["a0"], i["a1"], st.h, reach), "e": rules(t, z, i["a0"], i["a1"], st.h5, reach), "w": st.w(d["g"][m]) if m.any() else np.zeros(0),
                "br": int(st.cal.pvals(d["g"][m]).min(0).argmin()) if m.any() else -1}
    return R


def summary(st, R, ks, names):
    o = {"n": len(ks), "observable": float(np.mean([R[k]["obs"] for k in ks]))}
    for lab, tag in (("f", ""), ("e", "_fa5")):
        a = np.array([R[k][lab] for k in ks], float); dl = a[:, 2][a[:, 0] == 1]
        o.update({f"strict{tag}": a[:, 0].mean(), f"reach{tag}": a[:, 1].mean(), f"delay_med{tag}": np.median(dl) if len(dl) else None, f"delay_p95{tag}": np.percentile(dl, 95) if len(dl) else None,
                  f"pre{tag}": a[:, 3].mean(), f"running{tag}": a[:, 4].mean(), f"after_only{tag}": a[:, 5].mean()})
    p = np.concatenate([R[k]["w"] for k in ks]); o["n_windows"] = len(p)
    if len(p): o["auc"] = D.auc(st.wneg, p); o["auc_pr"] = average_precision(st.wneg, p); o["auc_pr_base"] = len(p) / (len(p) + len(st.wneg))
    o["branch"] = {names[b]: int(sum(R[k]["br"] == b and R[k]["f"][0] for k in ks)) for b in range(len(names))}
    return o


def selfcheck():
    """Alarm rules on constructed series: t = 8, 16, ..., attack [30, 60]."""
    t = np.arange(1, 13) * 8.0; z = np.zeros(12); f = lambda on, reach=16.0: rules(t, np.where(np.isin(np.arange(12), on), 2.0, 0.0), 30.0, 60.0, 1.0, reach)
    want = {(4, 5): (True, True, 10.0, False, False, False), (1,): (False, False, np.nan, True, False, False), (2, 3, 4): (False, False, np.nan, True, True, False),
            (7,): (False, True, np.nan, False, False, True), (1, 5): (True, True, 18.0, True, False, False), (10,): (False, False, np.nan, False, False, True), (): (False, False, np.nan, False, False, False)}
    for on, w in want.items():
        g = f(list(on))
        if not all(x == y or (x != x and y != y) for x, y in zip(g, w)): fail(f"rules {on} {g} {w}")
    if f([7], 0.0)[1]: fail("reach 0")
    if abs(average_precision(np.array([.1, .4]), np.array([.35, .8])) - 0.8333333333) > 1e-9: fail("average precision")


def main():
    pos = sys.argv[1:5]; opt = sys.argv[5:]; SPEC, TK, REF = (json.load(open(p)) for p in pos[:3]); REF = REF["runs"]
    AT = opt[opt.index("--attacks") + 1:opt.index("--attacks") + 3] if "--attacks" in opt else None; BN = opt[opt.index("--base") + 1] if "--base" in opt else None
    selfcheck(); I = json.load(open(AT[0])) if AT else None; cache = {}
    if I and any(i["takeoff"] is None for i in I.values()): fail("attack mission without take-off time")
    def load(p):
        if p not in cache: cache[p] = pickle.load(open(p, "rb"))
        return cache[p]
    def attack(p):
        d, n = load(str(Path(AT[1]) / Path(p).name)), load(p)
        if d["meta"]["columns"] != n["meta"]["columns"] or not np.array_equal(d["meta"]["train_cols"], n["meta"]["train_cols"], equal_nan=True) or d["meta"]["tooltest_ref"] > 1e-5: fail(f"attack dump {p}")
        if {k.split(":", 1)[1] for k in d["missions"]} | set(d["meta"]["not_scored"]) != set(I): fail(f"missions of {p}")
        return d
    RUNS = []  # (label, seed, branch names, normal missions, attack missions, reference)
    for it in SPEC:
        for v in ("V0", FROZEN[it["family"]]):
            B = {b: it["branches"][b] for b in it["variants"][v]}; one = lambda get: join(get(it["branches"]["pos"][0]), [branch(load(s[0]), *s[1:], *([None] if len(s) == 2 else []), get(s[0])) for s in B.values()])
            RUNS.append((f"{it['family']} {v}", str(it["seed"]), list(B), one(load), one(attack) if AT else None, (REF[f"{it['family']}|{it['seed']}"], v)))
    if BN:
        dn = load(BN); k0 = load(SPEC[0]["branches"]["pos"][0])["missions"]
        if set(dn["missions"]) != set(k0) or any(not np.array_equal(dn["missions"][k]["t_end"], d["t_end"]) or dn["missions"][k].get("a0") != d.get("a0") or not np.array_equal(dn["missions"][k]["vz"], d["vz"]) for k, d in k0.items()): fail("comparison dump: missions, windows or segments differ from the detector dumps")
        for m, pre in BASE.items():
            ix = [i for i, c in enumerate(dn["meta"]["columns"]) if c.startswith(pre)]; nm = [dn["meta"]["columns"][i] for i in ix]; one = lambda d: join(d, [{k: q["cols"][:, i].astype(np.float64) for k, q in d["missions"].items()} for i in ix])
            RUNS.append((m, "-", nm, one(dn), one(attack(BN)) if AT else None, None))
    res, OUTC, dev, ties = {}, {}, 0.0, {}
    for lab, seed, names, MN, MA, ref in RUNS:
        st = Stage(MN, TK); syn = {k: {"type": d["split"], "variant": "", "a0": d["a0"], "a1": d["a1"]} for k, d in MN.items() if d["split"] not in ("val", "test")}
        Rs = outcomes(st, {k: MN[k] for k in syn}, syn, TK); types = sorted({i["type"] for i in syn.values()}); S = {t: summary(st, Rs, [k for k in syn if syn[k]["type"] == t], names) for t in types}
        if ref:
            r, v = ref; q = r["variants"][v]; dev = max(dev, abs(st.h - q["h"]), abs(st.fa_val - q["fa_val"]), abs(st.fa_test - q["fa_test"]), *[abs(S[t]["strict"] - x) for t, x in r["summary"]["strict_types"][v].items()])
        o = {"h": st.h, "h5": st.h5, "fa_val": st.fa_val, "fa_test": st.fa_test, "fa_test5": st.fa_test5, "branches": names, "tie_top": float(np.mean(st.wneg == st.wneg.max())), "tie_median": float(np.mean(st.wneg == np.median(st.wneg))), "synthetic": S}
        if AT:
            key = {k: {kk: i[kk] for kk in ("type", "variant", "a0", "a1")} for m, i in I.items() for k in (f"{i['type']}:{m}",)}; TKA = {m: i["takeoff"] for m, i in I.items()}
            R = outcomes(st, MA, key, TKA); G = {}
            for k, i in key.items(): G.setdefault(i["type"] if not i["variant"] else f"{i['type']}/{i['variant']}", []).append(k)
            G["c2_hijacking"] = [k for k, i in key.items() if i["type"] == "c2_hijacking"]; o["attacks"] = {g: summary(st, R, ks, names) for g, ks in sorted(G.items())}; OUTC.setdefault(lab, {})[seed] = R; GR = G
        res.setdefault(lab, {})[seed] = o
    print("TOOLTEST frozen reference (h, false alarms, strict per synthetic type) max dev", dev, "runs", len(RUNS), flush=True)
    if dev > 1e-12: fail("frozen reference")
    out = {"rule": "fahrplan_einfrieren 10.10", "runs": res}
    if AT:  # mean over the seeds, missions resampled (same draw for all detectors and seeds)
        out["bootstrap"] = {}; rng = np.random.default_rng(0)
        for g, ks in GR.items():
            W = rng.multinomial(len(ks), np.full(len(ks), 1 / len(ks)), NB) / len(ks); V = {(lab, x): np.mean([[s[k][x][0] for k in ks] for s in sd.values()], 0) for lab, sd in OUTC.items() for x in ("f", "e")}
            ci = lambda a: [float(a.mean()), *map(float, np.percentile(W @ a, [2.5, 97.5]))]; e = {"strict": {lab: ci(V[lab, "f"]) for lab in OUTC}, "strict_fa5": {lab: ci(V[lab, "e"]) for lab in OUTC}, "diff_fa5": {}}
            for lab in OUTC:
                if lab.startswith("Detektor"): e["diff_fa5"][lab] = {b: ci(V[lab, "e"] - V[b, "e"]) for b in OUTC if b not in (lab,) and (b in BASE or b.split()[0] == lab.split()[0])}
            out["bootstrap"][g] = e
    json.dump(out, open(pos[3], "w"), indent=1, default=float); print("ATTACK_EVAL_DONE", "with attacks" if AT else "synthetic only", flush=True)


if __name__ == "__main__": main()
