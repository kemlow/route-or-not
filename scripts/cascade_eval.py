"""Compare three families of "decision" strategies on the same 5 splits used by router_eval.py:

  A. Pre-routing   : decide from the question text only (tiny local router, LogReg on e5-small).
  B. LLM judge     : an LLM rates difficulty 1-10 (without answering); low -> cheap config, high -> strong config.
  C. Cascades      : first run two cheap configs; if their answers AGREE accept it, otherwise escalate.
                     (training-free, uses the actually generated answers)
  D. Learned cascade: run the two cheap configs, then a LogReg sees e5 embedding + agreement + cheap-answer
                     signals and picks which answer/config to use (paying for escalation only when needed).

Also: frontier-effort study on the HARD subset (astra-low vs astra-high on the same questions).
Outputs results/cascade_eval.json, results/strategies.csv, figures/strategies.png
"""
import json, itertools
from collections import defaultdict
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from router_eval import (load, hand_features, PerConfig, logreg, route_curve, hull, hull_acc_at, envelope,
                         split_reference, curve_metrics, summarize, ROUTE_CONFIGS, RES, FIG)
from grade import to_num, norm
from config import DATA

CHEAP = ["luna-none", "nano-low", "luna-med", "luna-high"]
STRONG = ["terra-low", "sol-low", "sol-high", "astra-low"]


def same(a, b, t):
    if a is None or b is None:
        return False
    if t == "mc":
        return a == b
    if t == "number":
        x, y = to_num(a), to_num(b)
        return x is not None and y is not None and abs(x - y) < 1e-6
    return norm(a) == norm(b)


def load_judge(name, ids):
    d = {}
    for l in (DATA / "judge" / f"{name}.jsonl").open(encoding="utf-8"):
        r = json.loads(l)
        v = r["difficulty"]
        d[r["id"]] = v if v is not None and 1 <= v <= 10 else np.nan   # out of range = judge answered instead
    return np.array([d.get(i, np.nan) for i in ids], dtype=float)


def main():
    ids, Y, C, meta, E = load()
    n, k = Y.shape
    ci = {c: j for j, c in enumerate(ROUTE_CONFIGS)}
    g = defaultdict(dict)
    for l in (DATA / "graded.jsonl").open(encoding="utf-8"):
        r = json.loads(l); g[r["id"]][r["config"]] = r
    pred = {c: [g[i][c]["pred"] for i in ids] for c in ROUTE_CONFIGS}
    atype = meta["answer_type"].values
    src = meta["source"].values
    res = dict()

    # ---------- judges: how well does the 1-10 rating predict correctness? ----------
    judges = {j: load_judge(j, ids) for j in ["luna-none", "terra-low"]}
    jstat = {}
    for jn, d in judges.items():
        valid = ~np.isnan(d)
        aucs = {c: float(roc_auc_score(Y[valid, ci[c]], -d[valid])) for c in ROUTE_CONFIGS}
        jstat[jn] = dict(invalid_rate=float(1 - valid.mean()), mean_auroc=float(np.mean(list(aucs.values()))),
                         auroc_per_config=aucs,
                         judge_cost_per_1k=1000 * np.mean([json.loads(l)["cost_usd"] for l in (DATA / "judge" / f"{jn}.jsonl").open(encoding="utf-8")]))
    res["judges"] = jstat

    # ---------- agreement statistics ----------
    agree = {}
    for a, b in itertools.combinations(CHEAP, 2):
        ag = np.array([same(x, y, t) for x, y, t in zip(pred[a], pred[b], atype)])
        agree[(a, b)] = ag
    res["agreement"] = {f"{a}+{b}": dict(agree_rate=float(ag.mean()),
                                          acc_when_agree=float(Y[ag, ci[a]].mean()),
                                          acc_when_disagree_a=float(Y[~ag, ci[a]].mean()))
                        for (a, b), ag in agree.items()}

    sss = StratifiedShuffleSplit(n_splits=5, test_size=0.25, random_state=0)
    pts = defaultdict(list)        # strategy -> list of (cost, acc) per seed  (single operating point)
    curves = defaultdict(list)     # strategy -> list of (cost array, acc array) per seed
    refs = []
    for seed, (tr, te) in enumerate(sss.split(np.zeros(n), src)):
        cbar = C[tr].mean(0)
        refs.append(split_reference(Y, C, tr, te))
        # A. pre-routing (tiny local router)
        X = np.c_[E["e5small"], hand_features(meta)]
        P = PerConfig(logreg).fit(X[tr], Y[tr]).predict(X[te])
        curves["A. tiny router (e5-small LogReg)"].append(route_curve(P, Y[te], C[te], cbar)[::-1])
        # B. judge threshold routing: cheap if d <= t else strong. pair chosen on TRAIN (best area), curve over t
        for jn, d in judges.items():
            dd = np.where(np.isnan(d), 5, d)
            jc = jstat[jn]["judge_cost_per_1k"] / 1000
            best = None
            for lo, hi in itertools.product(CHEAP, STRONG):
                accs = [np.where(dd[tr] <= t, Y[tr, ci[lo]], Y[tr, ci[hi]]).mean() for t in range(0, 11)]
                score = np.mean(accs)
                if best is None or score > best[0]:
                    best = (score, lo, hi)
            _, lo, hi = best
            acc = np.array([np.where(dd[te] <= t, Y[te, ci[lo]], Y[te, ci[hi]]).mean() for t in range(0, 11)])
            cost = np.array([np.where(dd[te] <= t, C[te, ci[lo]], C[te, ci[hi]]).mean() + jc for t in range(0, 11)])
            curves[f"B. LLM judge ({jn}), cheap/strong pair picked on train"].append((cost, acc))
            res.setdefault("judge_pairs", {}).setdefault(jn, []).append(f"{lo}/{hi}")
        # C. agreement cascades: all (cheap pair, escalation) combos, as operating points
        for (a, b), ag in agree.items():
            for e in STRONG:
                acc = np.where(ag[te], Y[te, ci[a]], Y[te, ci[e]]).mean()
                cost = (C[te, ci[a]] + C[te, ci[b]] + np.where(ag[te], 0, C[te, ci[e]])).mean()
                pts[f"C. cascade {a}+{b} -> {e}"].append((cost, acc))
        # D. learned cascade: always run luna-none + luna-med (cheap), then LogReg w/ agreement features
        a, b = "luna-none", "luna-med"
        ag = agree[(a, b)].astype(float)
        out_tok = np.log1p(np.array([g[i][b]["output_tokens"] for i in ids]))
        XD = np.c_[X, ag, out_tok, ag * out_tok]
        PD = PerConfig(logreg).fit(XD[tr], Y[tr]).predict(XD[te])
        base = C[te, ci[a]] + C[te, ci[b]]
        extra = C[te].copy(); extra[:, ci[a]] = 0; extra[:, ci[b]] = 0
        cb = cbar.copy(); cb[ci[a]] = 0; cb[ci[b]] = 0
        accs, costs = [], []
        for lam in np.concatenate([[0], np.geomspace(1e-1, 1e4, 120)]):
            ch = np.argmax(PD - lam * cb[None, :], 1)
            r = np.arange(len(ch))
            accs.append(Y[te][r, ch].mean()); costs.append((base + extra[r, ch]).mean())
        curves["D. learned cascade (luna-none+luna-med, then LogReg)"].append((np.array(costs), np.array(accs)))
        # single configs & oracle
        for c in ROUTE_CONFIGS:
            pts[f"single {c}"].append((C[te, ci[c]].mean(), Y[te, ci[c]].mean()))

    # ---------- summarise ----------
    single = {c: np.mean(pts[f"single {c}"], 0) for c in ROUTE_CONFIGS}
    h = hull([tuple(v) for v in single.values()])   # for plotting and for single operating points
    rows = []
    for name, v in pts.items():
        cst, acc = np.mean(v, 0); sd = np.std([x[1] for x in v])
        gains = [100 * (a - hull_acc_at(r[0], c)) for (c, a), r in zip(v, refs)]
        rows.append(dict(strategy=name, kind="point", cost_per_1k=1000 * cst, acc=acc, acc_std=sd,
                         gain_over_hull_pts=float(np.mean(gains)), gain_std=float(np.std(gains))))
    for name, cs in curves.items():
        ms = [curve_metrics(acc, cost, h_, ba, bc) for (cost, acc), (h_, _, ba, bc) in zip(cs, refs)]
        row = dict(strategy=name, kind="curve", max_acc=float(np.mean([acc.max() for _, acc in cs])))
        for key in ms[0]:
            mean, std, n_ok = summarize([m[key] for m in ms])
            row[key], row[key + "_std"] = mean, std
            if key.startswith("rel_cost"):
                row[key + "_reached"] = f"{n_ok}/{len(ms)}"
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("gain_over_hull_pts", ascending=False)
    df.to_csv(RES / "strategies.csv", index=False)
    res["best_single_per_split"] = [ROUTE_CONFIGS[r[1]] for r in refs]
    print(df.head(25).to_string())
    print(json.dumps({k: v for k, v in res.items() if k != "agreement"}, indent=1, default=float))

    # ---------- frontier effort on HARD subset ----------
    hard = {}
    for l in (DATA / "graded.jsonl").open(encoding="utf-8"):
        r = json.loads(l)
        if r["config"] == "astra-high":
            hard[r["id"]] = r
    hid = [i for i in ids if i in hard]
    fx = {"n": len(hid)}
    for c in ["luna-high", "sol-low", "sol-high", "astra-low"]:
        fx[c] = dict(acc=float(np.mean([g[i][c]["correct"] for i in hid])),
                     cost_per_1k=1000 * float(np.mean([g[i][c]["cost_usd"] for i in hid])))
    fx["astra-high"] = dict(acc=float(np.mean([hard[i]["correct"] for i in hid])),
                            cost_per_1k=1000 * float(np.mean([hard[i]["cost_usd"] for i in hid])))
    fx["by_source_n"] = pd.Series([g[i]["sol-low"]["source"] for i in hid]).value_counts().to_dict()
    res["frontier_hard_subset"] = fx
    print(json.dumps(fx, indent=1))
    json.dump(res, (RES / "cascade_eval.json").open("w"), indent=2, default=float)

    # ---------- figure ----------
    fig, ax = plt.subplots(figsize=(10, 6.5))
    for c, (x, y) in single.items():
        ax.scatter(1000 * x, y, color="k", zorder=5); ax.annotate(c, (1000 * x, y), xytext=(4, -10), textcoords="offset points", fontsize=8)
    ax.plot([1000 * p[0] for p in h], [p[1] for p in h], "k--", lw=1, label="single-config hull (random mixing)")
    cols = plt.cm.tab10.colors
    for i, (name, cs) in enumerate(curves.items()):
        grid = np.geomspace(min(c.min() for c, _ in cs), max(c.max() for c, _ in cs), 200)
        acc_g = np.nanmean([envelope(a, c, grid) for c, a in cs], 0)
        ax.plot(1000 * grid, acc_g, lw=2, color=cols[i % 10], label=name)
    cas = df[df.strategy.str.startswith("C.")].nlargest(6, "gain_over_hull_pts")
    ax.scatter(cas.cost_per_1k, cas.acc, marker="D", color="tab:red", zorder=6, label="C. agreement cascades (top 6)")
    ax.set_xscale("log"); ax.set_xlabel("cost per 1k questions (USD, log)"); ax.set_ylabel("accuracy")
    ax.set_ylim(0.70, 0.94); ax.grid(alpha=.3); ax.legend(fontsize=7, loc="lower right")
    ax.set_title(f"Decision strategies, test split mean over 5 seeds (n={n} questions)")
    fig.tight_layout(); fig.savefig(FIG / "strategies.png", dpi=150)


if __name__ == "__main__":
    main()
