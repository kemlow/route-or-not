"""Train and evaluate routers on the graded matrix. Writes results/*.json, results/*.csv and figures/*.png.

Protocol
  * Questions that have a graded answer from every ROUTE_CONFIG are used (complete matrix).
  * 5 repeated stratified (by source) 75/25 train/test splits, seeds 0..4. All numbers are test-set means
    (+- std across seeds). Hyper-parameters are picked by 5-fold CV on the training part only.
  * Each router predicts P(correct | question, config). Policy: pick argmax_c  P_c - lam * cost_c,
    with cost_c = mean training cost of config c. Sweeping lam traces a cost/accuracy curve.
  * Baselines: every single config; the convex hull of single configs (random mixing of two configs),
    and an oracle that picks the cheapest config that is correct (upper bound, not achievable).
"""
import json, os
from collections import defaultdict
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit, GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import DATA, ROOT

ROUTE_CONFIGS = ["luna-none", "nano-low", "luna-med", "luna-high", "terra-low", "sol-low", "sol-high", "astra-low"]
if os.environ.get("ROUTE_CONFIGS"):  # e.g. to evaluate a subset while runs are still in progress
    ROUTE_CONFIGS = os.environ["ROUTE_CONFIGS"].split(",")
# COST_FIELD=cost_std_usd re-runs everything with every call priced at the STANDARD tier (robustness check)
COST_FIELD = os.environ.get("COST_FIELD", "cost_usd")
_sub = "" if COST_FIELD == "cost_usd" else "standard_price"
RES, FIG = ROOT / "results" / _sub, ROOT / "figures" / _sub
RES.mkdir(exist_ok=True, parents=True); FIG.mkdir(exist_ok=True, parents=True)
SEEDS = range(5)
LAMS = np.concatenate([[0], np.geomspace(1e-1, 1e4, 120)])  # accuracy points traded per $ per question


def load():
    prompts = [json.loads(l) for l in (DATA / "prompts.jsonl").open(encoding="utf-8")]
    idx = {p["id"]: i for i, p in enumerate(prompts)}
    g = defaultdict(dict)
    for l in (DATA / "graded.jsonl").open(encoding="utf-8"):
        r = json.loads(l)
        g[r["id"]][r["config"]] = r
    ids = [p["id"] for p in prompts if all(c in g[p["id"]] for c in ROUTE_CONFIGS)]
    Y = np.array([[g[i][c]["correct"] for c in ROUTE_CONFIGS] for i in ids], dtype=float)
    C = np.array([[g[i][c][COST_FIELD] for c in ROUTE_CONFIGS] for i in ids])
    meta = pd.DataFrame([prompts[idx[i]] for i in ids])
    # label-noise suspects: MC questions where all strong configs agree on the same non-gold letter
    strong = [c for c in ["terra-low", "sol-low", "sol-high", "astra-low"] if c in ROUTE_CONFIGS]
    preds = [[g[i][c]["pred"] for c in strong] for i in ids]
    meta["noise_suspect"] = [m["answer_type"] == "mc" and len(set(p)) == 1 and p[0] is not None and p[0] != m["gold"]
                             for p, (_, m) in zip(preds, meta.iterrows())]
    rows = [idx[i] for i in ids]
    E = {k: np.load(DATA / "emb" / f"{k}.npy")[rows] for k in ["e5small", "oai3small"]}
    return ids, Y, C, meta, E


def hand_features(meta):
    t = meta["prompt"]
    return np.c_[np.log1p(t.str.len()), t.str.count(r"\$|\\frac|\^").clip(0, 30) / 30,
                 t.str.count(r"\d").clip(0, 100) / 100, (meta["lang"] == "zh").astype(float),
                 t.str.contains(r"\nA\. ").astype(float)]


# ---------------- predictors: fit(X_tr, Y_tr) -> predict_proba(X_te) of shape (n, n_cfg) -------------
class Prior:            # no question information at all
    def fit(self, X, Y, **k): self.p = Y.mean(0); return self
    def predict(self, X, **k): return np.tile(self.p, (len(X), 1))


class SourcePrior:      # knows which benchmark the question came from (a strong, but "cheating" baseline)
    def fit(self, X, Y, src=None, **k):
        self.p = {s: Y[src == s].mean(0) for s in np.unique(src)}; self.g = Y.mean(0); return self
    def predict(self, X, src=None, **k): return np.array([self.p.get(s, self.g) for s in src])


class PerConfig:
    def __init__(self, make): self.make = make
    def fit(self, X, Y, **k):
        self.m = []
        for j in range(Y.shape[1]):
            y = Y[:, j]
            self.m.append(("const", y.mean()) if y.min() == y.max() else ("model", self.make().fit(X, y)))
        return self
    def predict(self, X, **k):
        return np.stack([np.full(len(X), m) if t == "const" else m.predict_proba(X)[:, 1] for t, m in self.m], 1)


def logreg():
    return GridSearchCV(LogisticRegression(max_iter=3000), {"C": [0.03, 0.1, 0.3, 1, 3]},
                        cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="neg_log_loss")


def knn():
    return GridSearchCV(KNeighborsClassifier(metric="cosine", weights="distance"), {"n_neighbors": [10, 25, 50, 100]},
                        cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="neg_log_loss")


# ---------------- evaluation ----------------
def route_curve(P, Y, C, cbar):
    acc, cost = [], []
    for lam in LAMS:
        ch = np.argmax(P - lam * cbar[None, :], 1)
        r = np.arange(len(ch))
        acc.append(Y[r, ch].mean()); cost.append(C[r, ch].mean())
    return np.array(acc), np.array(cost)


def hull(points):
    """Upper-left convex hull of (cost, acc) points = best accuracy achievable by randomly mixing configs."""
    pts = sorted(points)
    h = []
    for p in pts:
        while len(h) >= 2 and (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= (p[1] - h[-2][1]) * (h[-1][0] - h[-2][0]):
            h.pop()
        if not h or p[1] > h[-1][1]:
            h.append(p)
    return h


def hull_acc_at(h, c):
    xs, ys = zip(*h)
    return float(np.interp(c, xs, ys))


def cost_to_reach(acc, cost, target):
    ok = acc >= target - 1e-9
    return float(cost[ok].min()) if ok.any() else float("nan")


def hull_cost_to(h, target):
    xs, ys = zip(*h)
    if target > max(ys) + 1e-12:
        return float("nan")
    return float(np.interp(target, ys, xs)) if target >= ys[0] else float(xs[0])


def envelope(acc, cost, grid):
    """best accuracy reachable by the router with mean cost <= c, for every c in grid"""
    return np.array([acc[cost <= c].max() if (cost <= c).any() else np.nan for c in grid])


def split_reference(Y, C, tr, te):
    """Per split: hull of the single configs on the test part, and the best single config chosen on train."""
    h = hull([(C[te, j].mean(), Y[te, j].mean()) for j in range(Y.shape[1])])
    best_j = int(np.argmax(Y[tr].mean(0)))
    return h, best_j, Y[te, best_j].mean(), C[te, best_j].mean()


def curve_metrics(acc, cost, h, best_acc, best_cost):
    """Shared by all evaluation scripts so every table uses the same definitions.

    gain_over_hull_pts: mean (router envelope - hull) over a log-spaced cost grid from the cheapest config to the
    best single config, in accuracy points. rel_cost_to_X: cost needed to reach X% of the best single config's
    accuracy, relative to that config's cost (nan if never reached)."""
    grid = np.geomspace(h[0][0], best_cost, 50)
    m = {"gain_over_hull_pts": 100 * float(np.nanmean(envelope(acc, cost, grid) - np.array([hull_acc_at(h, c) for c in grid])))}
    for frac in (0.95, 0.99, 1.0):
        m[f"rel_cost_to_{int(frac * 100)}pct_best"] = cost_to_reach(acc, cost, frac * best_acc) / best_cost
    return m


def summarize(values):
    """[mean, std, n_valid] over splits; n_valid < n_splits means some splits never reached the target."""
    v = np.array(values, float)
    return [float(np.nanmean(v)), float(np.nanstd(v)), int((~np.isnan(v)).sum())]


def main():
    ids, Y, C, meta, E = load()
    n, k = Y.shape
    print(f"complete questions: {n}  configs: {k}  noise suspects: {int(meta.noise_suspect.sum())}")
    src = meta["source"].values
    feats = {
        "e5small": np.c_[E["e5small"], hand_features(meta)],
        "oai3small": np.c_[E["oai3small"], hand_features(meta)],
    }
    routers = {
        "prior (no features)": (Prior, None),
        "source-prior (knows benchmark)": (SourcePrior, None),
        "kNN e5-small (local)": (lambda: PerConfig(knn), "e5small"),
        "LogReg e5-small (local)": (lambda: PerConfig(logreg), "e5small"),
        "LogReg oai-3-small (API)": (lambda: PerConfig(logreg), "oai3small"),
    }
    subsets = {"all": np.ones(n, bool), "clean": ~meta.noise_suspect.values}
    out = defaultdict(lambda: defaultdict(list))
    curves = defaultdict(list)
    single = defaultdict(list)
    sss = StratifiedShuffleSplit(n_splits=len(SEEDS), test_size=0.25, random_state=0)
    for seed, (tr, te) in enumerate(sss.split(np.zeros(n), src)):
        cbar = C[tr].mean(0)
        for j, c in enumerate(ROUTE_CONFIGS):
            single[c].append((C[te, j].mean(), Y[te, j].mean()))
        # cheapest correct: among correct configs choose min cost
        oc = []
        for r in te:
            okc = np.where(Y[r] > 0)[0]
            oc.append(okc[np.argmin(C[r, okc])] if len(okc) else int(np.argmin(cbar)))
        oc = np.array(oc)
        out["oracle"]["acc"].append(Y[te, oc].mean()); out["oracle"]["cost"].append(C[te, oc].mean())
        h, best_j, best_acc, best_cost = split_reference(Y, C, tr, te)
        for frac in (0.95, 0.99, 1.0):
            out["hull (random mixing)"][f"rel_cost_to_{int(frac*100)}pct_best"].append(hull_cost_to(h, frac * best_acc) / best_cost)
        for name, (mk, fk) in routers.items():
            X = feats[fk] if fk else np.zeros((n, 1))
            m = mk().fit(X[tr], Y[tr], src=src[tr])
            P = m.predict(X[te], src=src[te])
            acc, cost = route_curve(P, Y[te], C[te], cbar)
            curves[name].append((cost, acc))
            # metrics
            out[name]["max_acc"].append(acc.max())
            for key, v in curve_metrics(acc, cost, h, best_acc, best_cost).items():
                out[name][key].append(v)
            if not isinstance(m, (Prior,)):
                out[name]["mean_auroc"].append(float(np.nanmean([roc_auc_score(Y[te, j], P[:, j])
                                                for j in range(k) if 0 < Y[te, j].mean() < 1])))
            # Brier score of correctness predictions (calibration/quality of the decision model itself)
            out[name]["brier"].append(float(((P - Y[te]) ** 2).mean()))
            for sname, mask in subsets.items():
                mt = mask[te]
                a2, c2 = route_curve(P[mt], Y[te][mt], C[te][mt], cbar)
                out[name][f"acc_at_best_single_cost[{sname}]"].append(
                    float(np.interp(C[te][mt, best_j].mean(), c2[::-1], a2[::-1])) - Y[te][mt, best_j].mean())
        out["best_single"]["name"].append(ROUTE_CONFIGS[best_j])
        out["best_single"]["acc"].append(best_acc); out["best_single"]["cost"].append(best_cost)
        print(f"seed {seed} done", flush=True)

    # ---------- summary tables ----------
    summ = {}
    for name, d in out.items():
        summ[name] = {m: (v if m == "name" else summarize(v)) for m, v in d.items()}
    single_tab = {c: dict(cost_per_1k=1000 * np.mean([x[0] for x in v]), acc=np.mean([x[1] for x in v])) for c, v in single.items()}
    json.dump(dict(n_questions=n, configs=ROUTE_CONFIGS, single=single_tab, routers=summ,
                   noise_suspects=int(meta.noise_suspect.sum())), (RES / "router_eval.json").open("w"), indent=2)
    pd.DataFrame(single_tab).T.to_csv(RES / "single_configs.csv")
    print(json.dumps(single_tab, indent=1))
    for name, d in summ.items():
        print(name, {m: (v if isinstance(v, list) and isinstance(v[0], str) else (round(v[0], 4), round(v[1], 4)) if isinstance(v, list) else v) for m, v in d.items()})

    # ---------- per-source accuracy table ----------
    tab = pd.DataFrame(Y, columns=ROUTE_CONFIGS).assign(source=src).groupby("source").mean()
    tab.loc["ALL"] = Y.mean(0)
    tab.to_csv(RES / "accuracy_by_source.csv")
    ctab = pd.DataFrame(C * 1000, columns=ROUTE_CONFIGS).assign(source=src).groupby("source").mean()
    ctab.loc["ALL"] = C.mean(0) * 1000
    ctab.to_csv(RES / "cost_per_1k_by_source.csv")

    # ---------- figure: cost/accuracy ----------
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = plt.cm.tab10.colors
    for i, (name, cs) in enumerate(curves.items()):
        grid = np.geomspace(min(c.min() for c, _ in cs), max(c.max() for c, _ in cs), 200)
        acc_g = np.mean([np.interp(grid, c[::-1], a[::-1]) for c, a in cs], 0)
        ax.plot(grid * 1000, acc_g, label=name, color=colors[i], lw=2)
    sx = [single_tab[c]["cost_per_1k"] for c in ROUTE_CONFIGS]; sy = [single_tab[c]["acc"] for c in ROUTE_CONFIGS]
    ax.scatter(sx, sy, color="k", zorder=5)
    for c, x, y in zip(ROUTE_CONFIGS, sx, sy):
        ax.annotate(c, (x, y), textcoords="offset points", xytext=(4, -10), fontsize=8)
    h = hull(list(zip(sx, sy)))
    ax.plot([p[0] for p in h], [p[1] for p in h], "k--", lw=1, label="single-config hull (random mixing)")
    o = summ["oracle"]
    ax.scatter([o["cost"][0] * 1000], [o["acc"][0]], marker="*", s=200, color="gold", edgecolor="k", label="oracle (upper bound)", zorder=6)
    ax.set_xscale("log"); ax.set_xlabel("cost per 1k questions (USD, log)"); ax.set_ylabel("accuracy")
    ax.set_title(f"Routing among {k} OpenAI configs, test split, mean of {len(SEEDS)} seeds (n={n})")
    ax.grid(alpha=.3); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "cost_accuracy.png", dpi=150)

    # ---------- figure: per-source heatmap ----------
    fig, ax = plt.subplots(figsize=(10, 4.5))
    im = ax.imshow(tab.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(k), ROUTE_CONFIGS, rotation=30, ha="right"); ax.set_yticks(range(len(tab)), tab.index)
    for i in range(len(tab)):
        for j in range(k):
            ax.text(j, i, f"{tab.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="w" if tab.values[i, j] < .6 else "k")
    fig.colorbar(im); ax.set_title("accuracy by benchmark and config")
    fig.tight_layout(); fig.savefig(FIG / "accuracy_by_source.png", dpi=150)


if __name__ == "__main__":
    main()
