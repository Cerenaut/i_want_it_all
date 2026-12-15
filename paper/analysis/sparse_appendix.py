"""Sparse reward, appendix: the development pair (10 v 19, validation split; the pair the sparse-reward RL-STM was
tuned on), the two misleading-transfer pairs (3 v 19, 1 v 10; test split) and the evaluation pairs (1 v 5, 4 v 12),
with the dose-response of the RL-STM's remap advantage over LTM+S against the remap pair's zero-shot accuracy.
Run from the repository root:  PYTHONPATH=. python paper/analysis/sparse_appendix.py"""
import glob, json
import numpy as np
from scipy import stats
from single_stream import cifar

P = {"10v19 (development, validation)": ("runs_ss/cifar/rl_s8/nozero_s{}", "runs_ss/cifar/rl_s3/ltm_lr3e-4_s{}",
                                         "runs_ss/cifar/rl_s9/knn_reset_rep64_p16_k64_lr0.0001_s{}"),
     **{f"{p} ({kind})": tuple(f"runs_ss/cifar/{d}/{p}_{m}_s{{}}" for m in ("rl", "ltm", "knn"))
        for p, d, kind in (("p1v5", "rl_eval", "evaluation"), ("p4v12", "rl_eval", "evaluation"),
                           ("p3v19", "rl_mislead", "misleading"), ("p1v10", "rl_mislead", "misleading"))}}
HDR = ["remapOv", "remapGen", "live", "Res", "otherOv", "Prot", "Ov", "OvWP"]


def load(d):
    return [json.loads(l) for l in open(f"{d}/evals.jsonl")], json.load(open(f"{d}/schedule.json"))["phases"]


def zero_shot(d):
    recs, ph = load(d)
    r0 = [r for r in recs if r["phase"] == 1][0]
    return float(np.mean([r0["acc"][str(c)] for c in ph[1]["new"]]))


def metrics(d):
    recs, ph = load(d)
    M = cifar.score(recs, ph)
    st = np.load(f"{d}/steps.npz")
    k = (st["t"] >= ph[1]["start"]) & (st["t"] < ph[1]["start"] + ph[1]["length"])
    return [M["First pair"]["Overall (whole phase)"], M["First pair"]["Generalisation (whole phase)"],
            float((st["action"][k] == st["y"][k]).mean()), M["Resilience"], M["Other pairs"]["Overall (whole phase)"],
            M["Protection"], M["Overall"], M["Overall (whole phase)"]]


if __name__ == "__main__":
    pts = []
    for pair, (rl, ltm, knn) in P.items():
        print(f"\n{pair}\n  {'model':6s} " + " ".join(f"{h:>8s}" for h in HDR))
        Ms = {n: [metrics(p.format(s)) for s in range(3)] for n, p in (("rl", rl), ("ltm", ltm), ("knn", knn))}
        for n, v in Ms.items():
            print(f"  {n:6s} " + " ".join(f"{x:8.3f}" for x in np.mean(v, 0)))
        for s in range(3):
            pts.append((pair, s, zero_shot(ltm.format(s)), Ms["rl"][s][0] - Ms["ltm"][s][0], Ms["rl"][s][0] - Ms["knn"][s][0]))
        print(f"  zero-shot {np.mean([p[2] for p in pts[-3:]]):.3f}; RL-STM remap advantage vs LTM+S "
              f"{np.mean([p[3] for p in pts[-3:]]):+.3f}, vs kNN {np.mean([p[4] for p in pts[-3:]]):+.3f}")
    z, a = np.array([p[2] for p in pts]), np.array([p[3] for p in pts])
    dev = np.array([p[0].startswith("10v19") for p in pts])
    print("\nDose-response (RL-STM remap advantage over LTM+S vs zero-shot), 15 seed-pairs: Pearson r %+.2f (p %.3f); "
          "without the development pair: r %+.2f (p %.3f)" % (*stats.pearsonr(z, a), *stats.pearsonr(z[~dev], a[~dev])))
