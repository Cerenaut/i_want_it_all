"""rl_eval2 (Dave 10 Dec 2026): ER, FlyM and SDMLP under sparse reward on the evaluation pairs, each its classification setting plus the reward-only rule (as kNN). Was: Sparse-reward final runs on the evaluation pairs (Dave 8 Dec 2026): the development runs' stored args (rl_s8 nozero =
final RL-STM, rl_s3 ltm_lr3e-4 = LTM alone, rl_s9 knn reset rep64 = kNN head), with the pair, first pair, test split
and full training set (val_per_class 0, eval_split test) as the classification evaluation runs (eval_c1).
Seeds 0-2. Run from episodic_looking: python runs_ss/cifar/rl_eval2/build_runs.py"""
import argparse, json
from single_stream.run_cifar import parse_args
import single_stream.run_cifar as rc
SRC = {"er": "rl_s3/ltm_lr3e-4", "fly": "rl_s9/knn_reset_rep64_p16_k64_lr0.0001", "sdmlp": "rl_s9/knn_reset_rep64_p16_k64_lr0.0001"}
OVR = {"er": dict(replay_period=1, replay_steps=8, replay_batch=15, replay_live=True, alpha_replay=1.0, lr=0.0001),
       "fly": dict(head="fly", fly_kc=32000, fly_lr=2.0, head_replay=16.0),
       "sdmlp": dict(head="sdmlp", head_repeats=1, sdmlp_lr=0.5, sdmlp_centre=0.001, head_replay=16.0)}
PAIRS = {"p1v5": ("1,5", "32,39"), "p4v12": ("4,12", "51,34")}
# the parser, to render each stored arg as a flag
import sys
captured = {}
orig = argparse.ArgumentParser.parse_args
def grab(self, *a, **k):
    captured["p"] = self
    return orig(self, *a, **k)
argparse.ArgumentParser.parse_args = grab
parse_args(["--out", "x", "--pair", "10,19"] if True else [])
argparse.ArgumentParser.parse_args = orig
P = captured["p"]
acts = {a.dest: a for a in P._actions if a.dest != "help"}
lines = []
for tag, (pair, first) in PAIRS.items():
    for m, src in SRC.items():
        for s in (0, 1, 2):
            a = json.load(open(f"runs_ss/cifar/{src}_s{s}/args.json"))
            a.update(pair=pair, first_pair=first, val_per_class=0, eval_split="test", seed=s, **OVR[m])
            out = f"runs_ss/cifar/rl_eval2/{tag}_{m}_s{s}"
            parts = []
            for k, v in a.items():
                if k == "out" or k not in acts:
                    continue
                act = acts[k]
                if act.default == v:
                    continue
                flag = act.option_strings[-1] if act.option_strings[-1].startswith("--") else act.option_strings[0]
                if isinstance(act, argparse._StoreTrueAction):
                    if v: parts.append(flag)
                elif isinstance(act, argparse._StoreFalseAction):
                    if not v: parts.append(flag)
                elif v is None or v == "":
                    continue
                else:
                    parts.append(f"{flag} {v}")
            lines.append(f"{out} " + " ".join(parts) + f" --out {out}")
open("runs_ss/cifar/rl_eval2/runs.txt", "w").write("\n".join(lines) + "\n")
print(len(lines), "runs")
