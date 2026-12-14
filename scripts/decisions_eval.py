"""Industry decision model (OpenAI Decisions API, gpt-6-luna) vs the local tiny router, same 5 splits.

  E1. zero-shot AUROC of each Decisions answer (small_ok, needs_reasoning, difficulty) for predicting correctness
  E2. zero-shot direct routing with the `tier` choice (small-fast->luna-none, small-reasoning->luna-med,
      large-fast->sol-low, large-reasoning->sol-high)
  E3. threshold routing on P(small_ok), cheap/strong pair picked on train
  E4. calibrated: LogReg on the 5 Decisions features only (trained on our labels, as the docs recommend)
  E5. hybrid: LogReg on e5-small + Decisions features
  plus: does `flawed` detect our label-noise suspects?
Outputs results[/standard_price]/decisions_eval.json and figures[/standard_price]/decisions_vs_local.png
"""
import json, itertools
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from router_eval import (load, hand_features, PerConfig, logreg, route_curve, hull, hull_acc_at, envelope,
                         split_reference, curve_metrics, summarize, ROUTE_CONFIGS, RES, FIG)
from config import DATA

CHEAP = ["luna-none", "nano-low", "luna-med", "luna-high"]
STRONG = ["terra-low", "sol-low", "sol-high", "astra-low"]
TIER_MAP = {"small-fast": "luna-none", "small-reasoning": "luna-med", "large-fast": "sol-low", "large-reasoning": "sol-high"}


def main():
    ids, Y, C, meta, E = load()
    n, k = Y.shape
    ci = {c: j for j, c in enumerate(ROUTE_CONFIGS)}
    rows = {}
    for l in (DATA / "decisions" / "luna-decisions.jsonl").open(encoding="utf-8"):
        r = json.loads(l); rows[r["id"]] = r
    def ans(i, name):
        return next(x for x in rows[i]["answers"] if x["name"] == name)
    F = np.array([[ans(i, "small_ok")["probability"], ans(i, "needs_reasoning")["probability"],
                   ans(i, "flawed")["probability"], ans(i, "difficulty")["score"],
                   ans(i, "difficulty")["confidence"]] for i in ids])
    tier = np.array([TIER_MAP[ans(i, "tier")["choice"]] for i in ids])
    dcost = np.array([rows[i]["cost_usd"] for i in ids])
    src = meta["source"].values
    res = dict(decision_cost_per_1k=1000 * dcost.mean(),
               latency_median_s=float(np.median([rows[i]["latency_s"] for i in ids])),
               tier_distribution={t: int((tier == c).sum()) for t, c in TIER_MAP.items()})

    # E1 zero-shot AUROC on the full set (no training involved)
    feats = {"small_ok": F[:, 0], "needs_reasoning (neg)": -F[:, 1], "difficulty score (neg)": -F[:, 3]}
    res["zero_shot_auroc"] = {fn: {c: float(roc_auc_score(Y[:, ci[c]], v)) for c in ROUTE_CONFIGS} for fn, v in feats.items()}
    for fn in feats:
        res["zero_shot_auroc"][fn]["MEAN"] = float(np.mean([res["zero_shot_auroc"][fn][c] for c in ROUTE_CONFIGS]))
    ns = meta.noise_suspect.values
    res["flawed_vs_noise_suspect_auroc"] = float(roc_auc_score(ns, F[:, 2]))
    res["flawed_mean_prob"] = dict(noise_suspect=float(F[ns, 2].mean()), others=float(F[~ns, 2].mean()))

    sss = StratifiedShuffleSplit(n_splits=5, test_size=0.25, random_state=0)
    curves = {k_: [] for k_ in ["A. tiny router (e5-small LogReg, local)", "E3. Decisions P(small_ok) threshold",
                                "E4. Decisions features + LogReg (calibrated on our labels)",
                                "E5. hybrid: e5-small + Decisions features",
                                "E5'. hybrid, decision call assumed free"]}
    pts, auc_split, single = [], {k_: [] for k_ in ["A", "E4", "E5", "E1 small_ok"]}, {c: [] for c in ROUTE_CONFIGS}
    X_e5 = np.c_[E["e5small"], hand_features(meta)]
    refs = []
    for seed, (tr, te) in enumerate(sss.split(np.zeros(n), src)):
        cbar = C[tr].mean(0)
        refs.append(split_reference(Y, C, tr, te))
        for c in ROUTE_CONFIGS:
            single[c].append((C[te, ci[c]].mean(), Y[te, ci[c]].mean()))
        jc = dcost[te].mean()
        for key, X in [("A", X_e5), ("E4", F), ("E5", np.c_[X_e5, F])]:
            P = PerConfig(logreg).fit(X[tr], Y[tr]).predict(X[te])
            cost, acc = route_curve(P, Y[te], C[te], cbar)[::-1]
            if key == "E5":   # counterfactual: same hybrid if the decision call were free
                curves["E5'. hybrid, decision call assumed free"].append((cost.copy(), acc))
            if key != "A":
                cost = cost + jc
            name = [n_ for n_ in curves if n_.startswith(key + ".")][0]
            curves[name].append((cost, acc))
            auc_split[key].append(np.mean([roc_auc_score(Y[te, j], P[:, j]) for j in range(k)]))
        auc_split["E1 small_ok"].append(np.mean([roc_auc_score(Y[te, j], F[te, 0]) for j in range(k)]))
        # E2 direct tier routing
        ch = np.array([ci[t] for t in tier[te]])
        r = np.arange(len(te))
        pts.append((C[te][r, ch].mean() + jc, Y[te][r, ch].mean()))
        # E3 threshold on small_ok, pair picked on train
        ths = np.linspace(0, 1, 41)
        best = max(((np.mean([np.where(F[tr, 0] >= t, Y[tr, ci[lo]], Y[tr, ci[hi]]).mean() for t in ths]), lo, hi)
                    for lo, hi in itertools.product(CHEAP, STRONG)))
        _, lo, hi = best
        acc = np.array([np.where(F[te, 0] >= t, Y[te, ci[lo]], Y[te, ci[hi]]).mean() for t in ths])
        cost = np.array([np.where(F[te, 0] >= t, C[te, ci[lo]], C[te, ci[hi]]).mean() + jc for t in ths])
        curves["E3. Decisions P(small_ok) threshold"].append((cost, acc))
        res.setdefault("E3_pairs", []).append(f"{lo}/{hi}")

    sp = {c: np.mean(v, 0) for c, v in single.items()}
    h = hull([tuple(v) for v in sp.values()])   # for the figure
    summ = {}
    for name, cs in curves.items():
        ms = [curve_metrics(a_, c_, h_, ba, bc) for (c_, a_), (h_, _, ba, bc) in zip(cs, refs)]
        summ[name] = {key: summarize([m[key] for m in ms]) for key in ms[0]}
        summ[name]["max_acc"] = float(np.mean([a_.max() for _, a_ in cs]))
    e2c, e2a = np.mean(pts, 0)
    summ["E2. Decisions `tier` choice, zero-shot"] = dict(
        cost_per_1k=1000 * e2c, acc=float(e2a),
        gain_over_hull_pts=summarize([100 * (a_ - hull_acc_at(r[0], c_)) for (c_, a_), r in zip(pts, refs)]))
    res["strategies"] = summ
    res["mean_auroc_test_splits"] = {k_: [float(np.mean(v)), float(np.std(v))] for k_, v in auc_split.items()}
    json.dump(res, (RES / "decisions_eval.json").open("w"), indent=2, default=float)
    print(json.dumps(res, indent=1, default=float))

    fig, ax = plt.subplots(figsize=(10, 6.5))
    for c, (x, y) in sp.items():
        ax.scatter(1000 * x, y, color="k", zorder=5); ax.annotate(c, (1000 * x, y), xytext=(4, -10), textcoords="offset points", fontsize=8)
    ax.plot([1000 * p[0] for p in h], [p[1] for p in h], "k--", lw=1, label="single-config hull (random mixing)")
    for i, (name, cs) in enumerate(curves.items()):
        grid = np.geomspace(min(c.min() for c, _ in cs), max(c.max() for c, _ in cs), 200)
        ax.plot(1000 * grid, np.nanmean([envelope(a_, c_, grid) for c_, a_ in cs], 0), lw=2, color=plt.cm.tab10.colors[i], label=name)
    ax.scatter([1000 * e2c], [e2a], marker="X", s=140, color="tab:purple", zorder=6, label="E2. Decisions `tier` choice (zero-shot)")
    ax.set_xscale("log"); ax.set_ylim(0.70, 0.94); ax.grid(alpha=.3); ax.legend(fontsize=7, loc="lower right")
    ax.set_xlabel("cost per 1k questions (USD, log), incl. decision cost"); ax.set_ylabel("accuracy")
    ax.set_title("OpenAI Decisions API vs local 20 ms router (test split, mean of 5 seeds)")
    fig.tight_layout(); fig.savefig(FIG / "decisions_vs_local.png", dpi=150)


if __name__ == "__main__":
    main()
