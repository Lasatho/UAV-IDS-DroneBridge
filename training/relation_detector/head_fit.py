"""Final relation head of one family and seed, fitted on TRAIN-split windows of mission half T1, scored on calibration
windows of half T2. Heads per path (step, hidden): 'all' (generator catalogue without the null generator; frozen),
'H_out' / 'Z_out' (one generator family held out; measurement only). Generators draw base and H-source windows from T1
only. Checks: null generator = normal traces (bit-identical); T1/T2 missions disjoint; fit identical to fit_clf 'lin'.
With --ref-dir (dumps of the relation-pair evaluation): traces of window set A equal the stored traces (float16 rounding),
transfer of the heads on the stored pairs, false alarm of the T2 threshold on the stored val pool.
usage: head_fit.py --fam rssm1 --data-ck P --ck TAG=PT ... --out DIR [--ref-dir DIR] [--smoke]"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent)); import head_lib as L
ap = argparse.ArgumentParser(); ap.add_argument("--fam", required=True); ap.add_argument("--data-ck", required=True)
ap.add_argument("--ck", action="append", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n-norm", type=int, default=6000); ap.add_argument("--n-gen", type=int, default=3000); ap.add_argument("--n-cal", type=int, default=8192)
ap.add_argument("--tt3-n", type=int, default=128); ap.add_argument("--ref-dir", default=""); ap.add_argument("--smoke", action="store_true")
a = ap.parse_args(); torch.set_num_threads(4)
if a.smoke: a.n_norm, a.n_gen, a.n_cal, a.tt3_n = 400, 200, 300, 32; L.EP = 2
O = Path(a.out); O.mkdir(parents=True, exist_ok=True); res = {"fam": a.fam, "src_md5": L.SRC, "args": vars(a)}
def save(): (O / f"head_{a.fam}.json").write_text(json.dumps(res, indent=1, default=float))
L.say("sources", L.SRC)
br = [L.load_branch(p.split("=", 1)[1]) for p in a.ck]; tags = [p.split("=", 1)[0] for p in a.ck]; D = br[0][3]; ix = D.ix
h = L.mission_halves(ix); t1, t2 = np.where(h == 0)[0], np.where(h == 1)[0]
m1, m2 = set(ix[t1, 0].tolist()), set(ix[t2, 0].tolist()); assert not (m1 & m2)  # tool test 4
res["tooltest4"] = {"T1_missions": len(m1), "T2_missions": len(m2), "T1_windows": len(t1), "T2_windows": len(t2), "overlap": 0}
L.say("train split", len(ix), "windows; T1", len(m1), "missions", len(t1), "windows; T2", len(m2), "missions", len(t2), "windows")
idn = np.random.default_rng(1).choice(t1, min(a.n_norm, len(t1)), replace=False)
idc = np.random.default_rng(2).choice(t2, min(a.n_cal, len(t2)), replace=False)
Wn = D.windows(idn); dv_full = D.dv; D.dv = L.Sub(dv_full, t1); D.idxA = np.searchsorted(t1, idn[:a.n_gen])  # generators on T1 only (H sources included)
assert np.array_equal(D.dv.keep[D.idxA], idn[:a.n_gen]); Tn = L.joint_traces(br, Wn); widths = Tn["step"][1]; res["widths"] = widths; res["tags"] = tags
L.say("normal traces", Tn["step"][0].shape, Tn["hidden"][0].shape, "widths", widths)
W, mis, G = L.generators(D); assert np.array_equal(W, Wn[:a.n_gen])
S = {p: {"norm": L.stats(Tn[p][0])} for p in ("step", "hidden")}; GS = {p: {} for p in S}
for name, g in G.items():
    X1, ok = g(); tr = L.joint_traces(br, X1)
    for p in S:
        if name.startswith("null"):  # tool test 1
            d = float(np.abs(tr[p][0] - Tn[p][0][:a.n_gen][ok]).max()); res[f"tooltest1/{p}"] = d; L.say("TOOLTEST1", p, d)
        else: GS[p][name] = L.stats(tr[p][0])
    L.say("gen", name, int(ok.sum()))
D.dv = dv_full; Wc = D.windows(idc); Tc = L.joint_traces(br, Wc)
for p in S: S[p]["cal"] = L.stats(Tc[p][0])
heads = {}
for p in S:
    for hn, drop in (("all", ("null",)), ("H_out", ("H", "null")), ("Z_out", ("Z", "null"))):
        gk = sorted(g for g in GS[p] if g.split("/")[0] not in drop)
        sc, P = L.fit_lin_save(S[p]["norm"], np.concatenate([GS[p][g] for g in gk])); P["gens"] = gk; heads[f"{p}/{hn}"] = P
        if hn == "all":  # identity with heads2.fit_clf (same inputs, same seed)
            ref = L.fit_clf(S[p]["norm"], np.concatenate([GS[p][g] for g in gk]), "lin")
            res[f"fit_identity/{p}"] = float(np.abs(ref(S[p]["cal"]) - sc(S[p]["cal"])).max())
        L.say("head", p, hn, "gens", len(gk))
torch.save({"heads": heads, "widths": widths, "tags": tags, "ck": a.ck, "fam": a.fam, "src_md5": L.SRC}, O / f"head_{a.fam}.pt")
np.savez(O / f"cal_{a.fam}.npz", idc=idc, mis=ix[idc, 0], m1=np.array(sorted(m1)), **{f"{p}__{hn}": L.head_score(heads[f"{p}/{hn}"])(S[p]["cal"]) for p in S for hn in ("all", "H_out", "Z_out")})
res["fa_train_split_cal_q99"] = {p: float(np.percentile(L.head_score(heads[f"{p}/all"])(S[p]["cal"]), 99)) for p in S}; save()
if not a.ref_dir: save(); L.say("HEADFIT_DONE"); sys.exit(0)
REF = Path(a.ref_dir)
# tool test 3: traces of val set A equal the stored traces
L.SPLIT[0] = "val"; brv = [L.load_branch(p.split("=", 1)[1]) for p in a.ck]; Dv = brv[0][3]
idxA = np.random.default_rng(0).choice(len(Dv.dv), min(3000, len(Dv.dv)), replace=False)[:a.tt3_n]
Tv = L.joint_traces(brv, Dv.windows(idxA)); Z = np.load(REF / f"v4_why_{a.fam}.npz")
for p in S:
    ref = Z[f"A__imu_delay__0__{p}__e0"][:a.tt3_n].astype(np.float32); x = Tv[p][0]
    res[f"tooltest3/{p}"] = float(np.abs(x - ref).max() / (np.abs(ref).max() + 1e-12)); L.say("TOOLTEST3", p, res[f"tooltest3/{p}"])
# tool test 5: transfer of the held-out heads on the stored pairs (set A, all windows) against lin_gen of v4_heads_A
HJ = json.load(open(REF / f"v4_heads_A_{a.fam}.json")); HOLD = {"nav/swap": "H_out"}
for p in S:
    for k in ("nav/swap", "nav/shift1", "nav/shift4", "imu_delay/2", "imu_delay/8"):
        kk = k.replace("/", "__"); e0, e1 = Z[f"A__{kk}__{p}__e0"].astype(np.float32), Z[f"A__{kk}__{p}__e1"].astype(np.float32)
        s0, s1 = L.stats(e0), L.stats(e1); y = np.r_[np.zeros(len(e0)), np.ones(len(e1))]; ref = HJ[p][f"lin_gen/{k}"]
        held = L.head_score(heads[f"{p}/{HOLD.get(k, 'Z_out')}"]); fin = L.head_score(heads[f"{p}/all"])
        v = L.auc(np.r_[held(s0), held(s1)], y); vf = L.auc(np.r_[fin(s0), fin(s1)], y)  # held-out head = fair comparison with lin_gen
        res[f"tooltest5/{p}/{k}"] = {"held_out": v, "final_all": vf, "lin_gen": ref, "ok_held": v >= ref - 0.05, "ok_final": vf >= ref - 0.05}
        L.say("TOOLTEST5", p, k, "held", round(v, 3), "final", round(vf, 3), "lin_gen", round(ref, 3))
# calibration transfer: share of the 16000 val pool windows of the v4_why dump above the T2 q99 / q99.9 of the final head
for p in S:
    sp = L.head_score(heads[f"{p}/all"])(L.stats(Z[f"pool__{p}"].astype(np.float32))); sc = L.head_score(heads[f"{p}/all"])(S[p]["cal"])
    res[f"caltransfer/{p}"] = {"n_pool": len(sp), "fa_at_T2_q99": float((sp > np.percentile(sc, 99)).mean()), "fa_at_T2_q999": float((sp > np.percentile(sc, 99.9)).mean()),
                               "median_shift_in_T2_IQR": float((np.median(sp) - np.median(sc)) / (np.subtract(*np.percentile(sc, [75, 25])) + 1e-12))}
    L.say("CALTRANSFER", p, res[f"caltransfer/{p}"])
save(); L.say("HEADFIT_DONE")
