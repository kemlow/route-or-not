"""Build a mixed, difficulty-spread prompt set with verifiable ground truth.

Output: data/prompts.jsonl  (one JSON object per question)
Fields: id, source, category, difficulty, lang, answer_type (mc|number|math), prompt, gold
"""
import json, random
from collections import defaultdict
from pathlib import Path
from datasets import load_dataset, get_dataset_config_names

random.seed(0)
OUT = Path(__file__).resolve().parents[1] / "data" / "prompts.jsonl"
OUT.parent.mkdir(parents=True, exist_ok=True)
LETTERS = "ABCDEFGHIJKLMNOP"
rows = []


def mc_prompt(question, options):
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))
    return f"{question.strip()}\n\n{opts}"


def stratified(items, key, n_total):
    groups = defaultdict(list)
    for it in items:
        groups[key(it)].append(it)
    per = max(1, n_total // len(groups))
    out = []
    for g in sorted(groups):
        random.shuffle(groups[g])
        out += groups[g][:per]
    return out


# MMLU-Pro: 10-option multiple choice, 14 categories, 50 each
d = list(load_dataset("TIGER-Lab/MMLU-Pro", split="test"))
for r in stratified(d, lambda r: r["category"], 700):
    rows.append(dict(id=f"mmlupro-{r['question_id']}", source="mmlu_pro", category=r["category"],
                     difficulty=None, lang="en", answer_type="mc",
                     prompt=mc_prompt(r["question"], r["options"]), gold=r["answer"]))

# SuperGPQA: graduate-level MC with an official difficulty label
d = list(load_dataset("m-a-p/SuperGPQA", split="train"))
for r in stratified(d, lambda r: r["difficulty"], 510):
    rows.append(dict(id=f"supergpqa-{r['uuid']}", source="supergpqa", category=r["discipline"],
                     difficulty=r["difficulty"], lang="en", answer_type="mc",
                     prompt=mc_prompt(r["question"], r["options"]), gold=r["answer_letter"]))

# MATH-500: competition math, level 1-5
for r in load_dataset("HuggingFaceH4/MATH-500", split="test"):
    rows.append(dict(id=f"math500-{r['unique_id']}", source="math500", category=r["subject"],
                     difficulty=f"level{r['level']}", lang="en", answer_type="math",
                     prompt=r["problem"], gold=r["answer"]))

# GSM8K: grade-school math (easy end)
d = list(load_dataset("openai/gsm8k", "main", split="test"))
random.shuffle(d)
for i, r in enumerate(d[:250]):
    gold = r["answer"].split("####")[-1].strip().replace(",", "")
    rows.append(dict(id=f"gsm8k-{i}", source="gsm8k", category="arithmetic", difficulty=None,
                     lang="en", answer_type="number", prompt=r["question"], gold=gold))

# AIME (hard end)
for r in load_dataset("AI-MO/aimo-validation-aime", split="train"):
    rows.append(dict(id=f"aime-{r['id']}", source="aime", category="competition", difficulty=None,
                     lang="en", answer_type="number", prompt=r["problem"], gold=str(r["answer"]).strip()))

# ARC-Challenge (easy end)
d = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test"))
random.shuffle(d)
for r in d[:150]:
    labels = r["choices"]["label"]
    if r["answerKey"] not in labels:
        continue
    gold = LETTERS[labels.index(r["answerKey"])]
    rows.append(dict(id=f"arc-{r['id']}", source="arc", category="science", difficulty=None,
                     lang="en", answer_type="mc", prompt=mc_prompt(r["question"], r["choices"]["text"]), gold=gold))

# C-Eval (Chinese): val split across all subjects
ceval = []
for cfg in get_dataset_config_names("ceval/ceval-exam"):
    for r in load_dataset("ceval/ceval-exam", cfg, split="val"):
        ceval.append((cfg, r))
random.shuffle(ceval)
for cfg, r in ceval[:400]:
    rows.append(dict(id=f"ceval-{cfg}-{r['id']}", source="ceval", category=cfg, difficulty=None,
                     lang="zh", answer_type="mc", prompt=mc_prompt(r["question"], [r["A"], r["B"], r["C"], r["D"]]),
                     gold=r["answer"]))

random.shuffle(rows)
with OUT.open("w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
from collections import Counter
print(len(rows), Counter(r["source"] for r in rows))
