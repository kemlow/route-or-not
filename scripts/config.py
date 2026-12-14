"""Single source of truth for model configs, prices and prompt templates."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"

# USD per 1M tokens, from https://developers.openai.com/api/docs/pricing (fetched 2026-12-01).
# (input, cached_input, output)
PRICES = {
    ("gpt-5-nano", "default"): (0.05, 0.005, 0.40),
    ("gpt-5-nano", "flex"): (0.025, 0.0025, 0.20),
    ("gpt-6-luna", "default"): (0.10, 0.01, 0.50),
    ("gpt-6-luna", "flex"): (0.05, 0.005, 0.25),
    ("gpt-6.1-terra", "default"): (1.00, 0.05, 5.00),
    ("gpt-6.1-terra", "flex"): (0.50, 0.025, 2.50),
    ("gpt-6.1-sol", "default"): (2.00, 0.10, 10.00),
    ("gpt-6.1-sol", "flex"): (1.00, 0.05, 5.00),
    ("gpt-6.2-astra", "default"): (8.00, 0.40, 40.00),
}

# Ordered cheap -> expensive. `tier` is the preferred service tier; flex falls back to default on 429.
CONFIGS = {
    "nano-low":   dict(model="gpt-5-nano",    effort="low",    tier="default", max_out=12000),
    "luna-none":  dict(model="gpt-6-luna",    effort="none",   tier="default", max_out=8000),
    "luna-med":   dict(model="gpt-6-luna",    effort="medium", tier="default", max_out=16000),
    "terra-low":  dict(model="gpt-6.1-terra", effort="low",    tier="flex",    max_out=12000),
    "sol-low":    dict(model="gpt-6.1-sol",   effort="low",    tier="flex",    max_out=12000),
    "astra-low":  dict(model="gpt-6.2-astra", effort="low",    tier="default", max_out=12000),
    # "think harder" axis: same model, higher reasoning effort
    "luna-high":  dict(model="gpt-6-luna",    effort="high",   tier="default", max_out=32000),
    "sol-high":   dict(model="gpt-6.1-sol",   effort="high",   tier="flex",    max_out=32000),
    # frontier ceiling, run only on the HARD subset (see run_models.py --subset hard)
    "astra-high": dict(model="gpt-6.2-astra", effort="high",   tier="default", max_out=32000),
    # second independent samples (same settings) to measure run-to-run noise / self-consistency
    "luna-none-r2": dict(model="gpt-6-luna",  effort="none",   tier="default", max_out=8000),
    "luna-med-r2":  dict(model="gpt-6-luna",  effort="medium", tier="default", max_out=16000),
    "luna-high-r2": dict(model="gpt-6-luna",  effort="high",   tier="default", max_out=32000),
}

def is_hard(p):
    return p["source"] == "aime" or p.get("difficulty") in ("level5", "hard")

INSTRUCTIONS = {
    "mc": ("Answer the following multiple-choice question. Reason as much as you need, then finish "
           "your response with a final line exactly of the form 'ANSWER: X', where X is the letter of "
           "the correct option."),
    "number": ("Solve the following problem. Reason as much as you need, then finish your response with "
               "a final line exactly of the form 'ANSWER: N', where N is the final numeric answer only."),
    "math": ("Solve the following problem. Reason as much as you need, then finish your response with a "
             "final line exactly of the form 'ANSWER: <final answer>', giving the answer in simplest exact "
             "form (LaTeX allowed, no \\boxed)."),
}


def cost_usd(model, tier, inp, cached, out):
    key = (model, tier if (model, tier) in PRICES else "default")
    p_in, p_cached, p_out = PRICES[key]
    return ((inp - cached) * p_in + cached * p_cached + out * p_out) / 1e6
