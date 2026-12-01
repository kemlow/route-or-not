"""Fit the shipped router on ALL complete questions and save it to router/.

The router = frozen multilingual-e5-small embedding + 5 hand features -> one logistic regression per config
predicting P(correct). Hyper-parameter C is chosen by 5-fold CV (same as in router_eval.py).
"""
import json
import joblib, numpy as np
from router_eval import load, hand_features, PerConfig, logreg, ROUTE_CONFIGS
from config import CONFIGS, PRICES, ROOT

ids, Y, C, meta, E = load()
X = np.c_[E["e5small"], hand_features(meta)]
m = PerConfig(logreg).fit(X, Y)
out = ROOT / "router"
out.mkdir(exist_ok=True)
models = [(t, (v if t == "const" else v.best_estimator_)) for t, v in m.m]
joblib.dump(models, out / "heads.joblib")
json.dump(dict(
    encoder="intfloat/multilingual-e5-small", encoder_prefix="query: ",
    configs=ROUTE_CONFIGS,
    config_details={c: dict(model=CONFIGS[c]["model"], reasoning_effort=CONFIGS[c]["effort"],
                            service_tier=CONFIGS[c]["tier"]) for c in ROUTE_CONFIGS},
    mean_cost_usd=dict(zip(ROUTE_CONFIGS, C.mean(0).tolist())),
    train_accuracy=dict(zip(ROUTE_CONFIGS, Y.mean(0).tolist())),
    chosen_C={c: (None if t == "const" else v.best_params_["C"]) for c, (t, v) in zip(ROUTE_CONFIGS, m.m)},
    n_train=len(ids), prices_usd_per_1m={f"{k[0]}|{k[1]}": v for k, v in PRICES.items()},
), (out / "meta.json").open("w"), indent=2)
print("saved router to", out)
