"""Run-to-run noise and self-consistency, from a second independent sample of the luna configs.

For each config c with a replicate c-r2:
  * accuracy of run 1 vs run 2 and the paired difference (McNemar-style flip counts)
  * per-question flip rate (correct in one run, wrong in the other)
  * self-agreement rate and accuracy when the two runs agree / disagree
  * self-consistency cascade: run c twice; agree -> accept, else escalate to sol-low (vs. the cross-model cascade)
Outputs results/replicate_eval.json
"""
import json
from collections import defaultdict
import numpy as np
from config import DATA, ROOT
from cascade_eval import same

g = defaultdict(dict)
for l in (DATA / "graded.jsonl").open(encoding="utf-8"):
    r = json.loads(l); g[r["id"]][r["config"]] = r
prompts = {json.loads(l)["id"]: json.loads(l) for l in (DATA / "prompts.jsonl").open(encoding="utf-8")}
out = {}
for c in ["luna-none", "luna-med", "luna-high"]:
    r2 = c + "-r2"
    ids = [i for i in g if c in g[i] and r2 in g[i] and "sol-low" in g[i]]
    if not ids:
        continue
    y1 = np.array([g[i][c]["correct"] for i in ids], float); y2 = np.array([g[i][r2]["correct"] for i in ids], float)
    ag = np.array([same(g[i][c]["pred"], g[i][r2]["pred"], prompts[i]["answer_type"]) for i in ids])
    ys = np.array([g[i]["sol-low"]["correct"] for i in ids], float)
    cost = lambda cf: np.array([g[i][cf]["cost_std_usd"] for i in ids])
    casc_acc = np.where(ag, y1, ys).mean()
    casc_cost = (cost(c) + cost(r2) + np.where(ag, 0, cost("sol-low"))).mean()
    rng = np.random.default_rng(0)
    boot = [(y1[s] - y2[s]).mean() for s in (rng.integers(0, len(ids), len(ids)) for _ in range(2000))]
    out[c] = dict(n=len(ids), acc_run1=y1.mean(), acc_run2=y2.mean(), diff_pts=100 * (y1 - y2).mean(),
                  diff_ci95_pts=[100 * float(np.percentile(boot, 2.5)), 100 * float(np.percentile(boot, 97.5))],
                  flip_rate=float((y1 != y2).mean()), right_then_wrong=int(((y1 == 1) & (y2 == 0)).sum()),
                  wrong_then_right=int(((y1 == 0) & (y2 == 1)).sum()),
                  self_agree_rate=float(ag.mean()), acc_when_self_agree=float(y1[ag].mean()),
                  acc_when_self_disagree=float(y1[~ag].mean()),
                  self_consistency_cascade_to_sol_low=dict(acc=float(casc_acc), cost_std_per_1k=1000 * float(casc_cost)))
json.dump(out, (ROOT / "results" / "replicate_eval.json").open("w"), indent=2, default=float)
print(json.dumps(out, indent=1, default=float))
