"""CIFAR-100 classification, appendix: fast learning on the hard cases, on the evaluation pairs. Per model: the gain in
memorisation of a new class's shown samples over the phase-start checkpoint (window: the first two pairs), a new
class's first shown sample recognised (mem_f at n = 1), and on the remap pair alone the gain and the old-class drop.
Run from the repository root:  PYTHONPATH=. python paper/analysis/cifar_fast.py"""
import collections, glob, json
import numpy as np
from single_stream import cifar

RUNS = {"LTM": "ladder1", "LTM+S": "ltm_i4_unif", "ER": "er_b15_s8", "kNN": "knn_reset_rep64_p16", "kNN, kept": "knn_keep_rep4",
        "FlyM": "fly_reset_kc32000_rep16_p16", "RL-STM": "rl_tok_k64"}


def gains(recs, ph, phases):
    o = collections.defaultdict(list)
    for i in phases:
        rs = [r for r in recs if r["phase"] == i]
        r0, p = rs[0], ph[i]
        old = [c for c in r0["seen"] if c not in p["new"]]
        pool = lambda r: np.mean([r["acc"][str(c)] for c in old])
        o["drop"].append(pool(r0) - min(pool(r) for r in rs))
        for f in map(str, p["new"]):
            at = {}
            for r in rs:
                if r.get("n") and f in r["n"]:
                    at.setdefault(r["n"][f], r)
            for n in cifar.POINTS:
                if n in at:
                    o["dmemf"].append(at[n]["mem"][f] - r0["acc"][f])
                    if n == 1:
                        o["memf1"].append(at[n]["mem"][f])
    return {k: float(np.mean(v)) for k, v in o.items()}


if __name__ == "__main__":
    for pair in ("p1v5", "p4v12"):
        print(f"\n{pair}: model, window mem_f gain, mem_f at n=1, remap mem_f gain, remap old-class drop")
        for lab, cfg in RUNS.items():
            W, Rm = [], []
            for d in sorted(glob.glob(f"runs_ss/cifar/eval_c1/{pair}_{cfg}_c*_s?")):
                recs = [json.loads(l) for l in open(f"{d}/evals.jsonl")]; ph = json.load(open(f"{d}/schedule.json"))["phases"]
                W.append(gains(recs, ph, (1, 2))); Rm.append(gains(recs, ph, (1,)))
            m = lambda L, k: np.mean([x[k] for x in L])
            print(f"  {lab:10s} {m(W, 'dmemf'):+.3f} {m(W, 'memf1'):.2f} {m(Rm, 'dmemf'):+.3f} {m(Rm, 'drop'):.3f}")
