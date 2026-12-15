"""
Coarse pairs ranked by learning headroom (Dave 1 Dec 2026: pick pairs where there is something new to learn that
transfer doesn't already give and that needs plasticity to remap existing knowledge). From the 190-pair transfer probe
(episodic_looking/runs_ss/cifar/transfer_probe_all/transfer.json; frozen tokens, training split only):
  ref   probe trained on all 10 fine classes, accuracy on the held-out class h  (learnable)
  k1    trained on 1 sibling per side, h excluded (the stream's first introduction; mean of 4 draws)
  k4    trained on the 4 other fine classes per side (late introductions)
Per pair, means over its 10 fine classes: headroom1 = ref - k1, headroom4 = ref - k4; remap = fine classes whose k4
transfer is below .5 (the LTM's existing knowledge points at the wrong label). Eligible: ref >= .85.
    python rank_pairs.py <transfer.json>  > ranking.txt
"""
import json, os, sys
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(sys.argv[1]))["pairs"]
FLOOR = .85
rows = []
for p in D:
    per = p["per_fine"]
    rows.append({"pair": p["pair"], "names": p["names"], "ref": p["ref"], "k1": p["k1"], "k4": p["k4"],
                 "head1": p["ref"] - p["k1"], "head4": p["ref"] - p["k4"],
                 "remap": [(r["name"], round(r["k4"], 2)) for r in sorted(per, key=lambda r: r["k4"]) if r["k4"] < .5],
                 "min_ref": min(r["ref"] for r in per)})
json.dump(rows, open(f"{H}/ranking.json", "w"), indent=1)
el = [r for r in rows if r["ref"] >= FLOOR]
ref_pairs = {(3, 7): "development", (2, 18): "easy", (10, 19): "medium", (0, 1): "hard"}


def show(rs, title):
    print(f"\n{title}")
    print(f"{'pair':7} {'ref':>5} {'k1':>5} {'k4':>5} {'head1':>6} {'head4':>6}  remap (k4 < .5)  names")
    for r in rs:
        tag = ref_pairs.get(tuple(r["pair"]), "")
        print(f"{r['pair'][0]:2d},{r['pair'][1]:2d}  {r['ref']:.3f} {r['k1']:.3f} {r['k4']:.3f} {r['head1']:+.3f} "
              f"{r['head4']:+.3f}  {', '.join(f'{n} {v:.2f}' for n, v in r['remap']) or '-':40} "
              f"{r['names'][0]} vs {r['names'][1]}" + (f"  [{tag}]" if tag else ""))


print(f"190 pairs; {len(el)} with ref >= {FLOOR}; {sum(bool(r['remap']) for r in el)} of those have a remap class")
show(sorted(el, key=lambda r: -r["head1"])[:25], "top 25 eligible by headroom1 (ref - k1)")
show(sorted(el, key=lambda r: -r["head4"])[:25], "top 25 eligible by headroom4 (ref - k4)")
show([r for r in rows if tuple(r["pair"]) in ref_pairs], "current pairs")
rk1 = {tuple(r["pair"]): i + 1 for i, r in enumerate(sorted(el, key=lambda r: -r["head1"]))}
print("\ncurrent pairs' rank among eligible by headroom1:", {v: rk1.get(k, "ineligible") for k, v in ref_pairs.items()})
print("headroom1 quantiles (eligible): " + " ".join(f"{q}:{np.quantile([r['head1'] for r in el], q):.3f}"
                                                   for q in (.1, .25, .5, .75, .9)))
