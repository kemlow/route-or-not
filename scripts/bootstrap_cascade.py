"""Paired bootstrap CI for training-free agreement cascades vs. the single-config hull at equal cost.

Cascades need no training, so they are evaluated on all questions. For each of B resamples of questions we
recompute every single config's (cost, acc), the hull, the cascade's (cost, acc), and the gain
  gain = acc_cascade - hull_acc(cost_cascade).
Reports mean gain and the 95% percentile interval, under both billed and standard pricing.
"""
import json, itertools
import numpy as np
from router_eval import ROUTE_CONFIGS, hull, hull_acc_at, ROOT
from cascade_eval import same, CHEAP, STRONG
from config import DATA

B = 2000
rng = np.random.default_rng(0)
g = {}
for l in (DATA / "graded.jsonl").open(encoding="utf-8"):
    r = json.loads(l); g.setdefault(r["id"], {})[r["config"]] = r
prompts = [json.loads(l) for l in (DATA / "prompts.jsonl").open(encoding="utf-8")]
ids = [p["id"] for p in prompts if all(c in g[p["id"]] for c in ROUTE_CONFIGS)]
atype = {p["id"]: p["answer_type"] for p in prompts}
Y = np.array([[g[i][c]["correct"] for c in ROUTE_CONFIGS] for i in ids], float)
ci = {c: j for j, c in enumerate(ROUTE_CONFIGS)}
out = {}
for field in ["cost_usd", "cost_std_usd"]:
    C = np.array([[g[i][c][field] for c in ROUTE_CONFIGS] for i in ids])
    res = {}
    for a, b in itertools.combinations(CHEAP, 2):
        ag = np.array([same(g[i][a]["pred"], g[i][b]["pred"], atype[i]) for i in ids])
        for e in STRONG:
            ya = np.where(ag, Y[:, ci[a]], Y[:, ci[e]])
            ca = C[:, ci[a]] + C[:, ci[b]] + np.where(ag, 0, C[:, ci[e]])
            gains = []
            for _ in range(B):
                s = rng.integers(0, len(ids), len(ids))
                h = hull([(C[s, j].mean(), Y[s, j].mean()) for j in range(len(ROUTE_CONFIGS))])
                gains.append(ya[s].mean() - hull_acc_at(h, ca[s].mean()))
            gains = 100 * np.array(gains)
            res[f"{a}+{b}->{e}"] = dict(cost_per_1k=1000 * ca.mean(), acc=ya.mean(), gain_pts=gains.mean(),
                                        ci95=[float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5))],
                                        p_gain_le_0=float((gains <= 0).mean()))
    out[field] = dict(sorted(res.items(), key=lambda kv: -kv[1]["gain_pts"]))
    print(field)
    for k, v in list(out[field].items())[:6]:
        print(f"  {k:<32} ${v['cost_per_1k']:.3f}/1k acc={v['acc']:.4f} gain={v['gain_pts']:+.2f} "
              f"CI95=[{v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f}] P(gain<=0)={v['p_gain_le_0']:.3f}")
json.dump(out, (ROOT / "results" / "bootstrap_cascades.json").open("w"), indent=2, default=float)
