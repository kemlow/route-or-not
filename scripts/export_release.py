"""Export analysis-ready files for HuggingFace / Kaggle into release/.

release/responses.parquet  long format: one row per (question, config)  incl. full model output text
release/questions.parquet  wide format: one row per question; correct_<cfg>, cost_<cfg>, judge ratings, flags
release/questions.csv      same as questions.parquet without prompt text (small, spreadsheet-friendly)
"""
import json
import pandas as pd
from config import DATA, RAW, ROOT, CONFIGS

REL = ROOT / "release"
REL.mkdir(exist_ok=True)
prompts = pd.DataFrame([json.loads(l) for l in (DATA / "prompts.jsonl").open(encoding="utf-8")])
raw = pd.DataFrame([json.loads(l) for p in sorted(RAW.glob("*.jsonl")) for l in p.open(encoding="utf-8")])
graded = pd.DataFrame([json.loads(l) for l in (DATA / "graded.jsonl").open(encoding="utf-8")])
long = (raw.merge(graded[["id", "config", "pred", "correct", "cost_std_usd"]], on=["id", "config"])
           .merge(prompts, on="id"))
long = long.rename(columns={"cost_usd": "cost_billed_usd", "cost_std_usd": "cost_standard_usd"})
cols = ["id", "source", "category", "difficulty", "lang", "answer_type", "prompt", "gold", "config", "model",
        "model_snapshot", "effort", "tier_used", "status", "output_text", "pred", "correct", "input_tokens",
        "cached_tokens", "output_tokens", "reasoning_tokens", "cost_billed_usd", "cost_standard_usd", "latency_s", "created_at"]
long[cols].to_parquet(REL / "responses.parquet", index=False)

wide = prompts.copy()
for c in sorted(long.config.unique(), key=list(CONFIGS).index):
    sub = long[long.config == c].set_index("id")
    wide[f"correct__{c}"] = wide.id.map(sub.correct)
    wide[f"cost_std__{c}"] = wide.id.map(sub.cost_standard_usd)
for j in ["luna-none", "terra-low"]:
    d = {}
    for l in (DATA / "judge" / f"{j}.jsonl").open(encoding="utf-8"):
        r = json.loads(l)
        v = r["difficulty"]
        d[r["id"]] = v if v is not None and 1 <= v <= 10 else None
    wide[f"judge_difficulty__{j}"] = wide.id.map(d)
strong = ["terra-low", "sol-low", "sol-high", "astra-low"]
pred = long.pivot(index="id", columns="config", values="pred")
wide["noise_suspect"] = [
    (a == "mc") and len(set(pred.loc[i, strong])) == 1 and pd.notna(pred.loc[i, strong[0]]) and pred.loc[i, strong[0]] != gld
    for i, a, gld in zip(wide.id, wide.answer_type, wide.gold)]
dec = []
for l in (DATA / "decisions" / "luna-decisions.jsonl").open(encoding="utf-8"):
    r = json.loads(l)
    a = {x["name"]: x for x in r["answers"]}
    dec.append(dict(id=r["id"], small_ok=a["small_ok"]["probability"], needs_reasoning=a["needs_reasoning"]["probability"],
                    flawed=a["flawed"]["probability"], difficulty_score=a["difficulty"]["score"],
                    difficulty_confidence=a["difficulty"]["confidence"], tier=a["tier"]["choice"],
                    input_tokens=r["input_tokens"], cost_usd=r["cost_usd"], latency_s=r["latency_s"]))
pd.DataFrame(dec).to_parquet(REL / "decisions.parquet", index=False)
wide.to_parquet(REL / "questions.parquet", index=False)
wide.drop(columns=["prompt"]).to_csv(REL / "questions.csv", index=False)
print(long.shape, wide.shape, "noise_suspect", int(wide.noise_suspect.sum()))
