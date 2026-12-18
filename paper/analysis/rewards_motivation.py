"""
The numbers in the appendix "From sparse reward to rewards vs labels" that come from the 3-way sparse version
(experiments/21_cifar_sparse/3way). The binary sparse-reward numbers come from build_sparse.py and sparse_appendix.py.

    PYTHONPATH=. python paper/analysis/rewards_motivation.py

1. +1s earned on the remap group in its introduction phase, development triple (RL-STM vs the supervised models).
2. The reward-trace control, development triple: remap-group gain of the RL-STM's own LTM, of LTM+S fed the RL-STM's
   +1s, and of LTM+S on its own (gain = whole-phase Generalisation of the first group minus its zero-shot).
3. The thinking trace: share of +1s arriving with p(y) >= 0.8 before thinking, and the number below 0.2.
4. The penalty loop (eval A 4 v 12 v 18, target p <= .2): p(penalised answer) on that image before and after.
"""
import glob, json
import numpy as np
from single_stream import cifar

R = "runs_ss/cifar"


def gain(dd, key="acc"):
    ph = json.load(open(f"{dd}/schedule.json"))["phases"]
    recs = [json.loads(l) for l in open(f"{dd}/evals.jsonl")]
    if key != "acc":
        recs = [{**r, "acc": r[key]} for r in recs]
    S = cifar.score(recs, ph)
    r0 = [r for r in recs if r["phase"] == 1][0]
    return S["First pair"]["Generalisation (whole phase)"] - np.mean([r0["acc"][str(c)] for c in ph[1]["new"]])


# 1. +1s on the remap group in phase 1, development triple
plus = {}
for m in ("ltm", "er", "knn", "fly", "rl"):
    v = []
    for dd in sorted(glob.glob(f"{R}/tri_dev/t10v19v7_{m}_s?")):
        ph = json.load(open(f"{dd}/schedule.json"))["phases"]; st = np.load(f"{dd}/steps.npz")
        k = np.isin(st["fine"], ph[1]["new"]) & (st["t"] < ph[2]["start"]) & (st["reward"] > 0)
        v.append(k.sum())
    plus[m] = np.mean(v)
sup = np.mean([plus[m] for m in ("ltm", "er", "knn", "fly")])
print(f"1. +1s on the remap group, phase 1, dev: RL-STM {plus['rl']:.1f}, supervised models {sup:.1f} "
      f"({', '.join(f'{m} {plus[m]:.1f}' for m in ('ltm', 'er', 'knn', 'fly'))}): {plus['rl'] / sup - 1:+.0%}")

# 2. the reward-trace control, development triple
own = np.mean([gain(f"{R}/tri_dev/t10v19v7_rl_s{s}", "acc_ltm") for s in (0, 1, 2)])
fed = np.mean([gain(f"{R}/tri_trace/t10v19v7_ltm_fed_rl_s{s}") for s in (0, 1, 2)])
alone = np.mean([gain(f"{R}/tri_dev/t10v19v7_ltm_s{s}") for s in (0, 1, 2)])
print(f"2. remap-group gain, dev: RL-STM's own LTM {own:+.3f}, LTM+S fed its +1s {fed:+.3f}, LTM+S on its own {alone:+.3f}")

# 3. the thinking trace: p(y) before thinking on each +1
p0 = np.array([json.loads(l)["p0"] for f in sorted(glob.glob(f"{R}/tri_think/*/stm_trace.jsonl")) for l in open(f)
               if json.loads(l).get("kind") != "avoid"])
print(f"3. +1s thought on: {len(p0)}; with p(y) >= 0.8 before thinking {np.mean(p0 >= 0.8):.0%}; below 0.2: {int((p0 < 0.2).sum())}")

# 4. the penalty loop, eval A, target p <= .2
a0, a1 = [], []
for f in sorted(glob.glob(f"{R}/tri_pen/t4v12v18_rl_T20_s?/stm_trace.jsonl")):
    for l in open(f):
        r = json.loads(l)
        if r.get("kind") == "avoid":
            a0.append(r["dist0"][r["action"]]); a1.append(r["dist_end"][r["action"]])
print(f"4. -1s thought on (eval A): {len(a0)}; p(penalised answer) on that image {np.mean(a0):.2f} -> {np.mean(a1):.2f}")
