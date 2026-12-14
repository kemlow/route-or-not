---
license: other
license_name: mixed-source-licenses
license_link: https://github.com/kemlow/route-or-not#license
language:
- en
- zh
task_categories:
- question-answering
- text-classification
tags:
- llm-routing
- model-routing
- cascades
- cost-efficiency
- reasoning-effort
- benchmark
- openai
pretty_name: route-or-not (GPT-6-era routing matrix)
size_categories:
- 10K<n<100K
configs:
- config_name: questions
  data_files: questions.parquet
- config_name: responses
  data_files: responses.parquet
- config_name: decisions
  data_files: decisions.parquet
---

# route-or-not: a 2,600 × 8 LLM routing matrix (OpenAI GPT-6 generation, Dec 2026)

Graded responses of 8 OpenAI model / reasoning-effort configurations on 2,600 questions with verifiable answers,
with full output text, token usage, latency and cost. Built to study LLM routing, cascades and "decision models".
Code, analysis and a local 20 ms router: https://github.com/kemlow/route-or-not

```python
from datasets import load_dataset

questions = load_dataset("kemlow/route-or-not", "questions", split="train")
responses = load_dataset("kemlow/route-or-not", "responses", split="train")
```

## Files

* `questions.parquet` (2,600 rows, wide): question, gold answer, source, category, difficulty, language, plus
  `correct__<config>`, `cost_std__<config>` (USD at standard price), `judge_difficulty__{luna-none,terra-low}` (LLM difficulty
  ratings 1–10, null = invalid) and `noise_suspect` (all strong configs agree on the same non-gold option).
* `responses.parquet` (28,723 rows, long): one row per (question, config): `output_text`, `pred`, `correct`, `input_tokens`,
  `cached_tokens`, `output_tokens`, `reasoning_tokens`, `cost_billed_usd`, `cost_standard_usd`, `latency_s`, `tier_used`,
  `model_snapshot`, `created_at`. Includes 123 `astra-high` rows on a random hard subset.
* `questions.csv`: `questions.parquet` without the prompt text.
* `decisions.parquet`: OpenAI Decisions API (`gpt-6-luna`) answers per question: `small_ok`, `needs_reasoning`, `flawed`
  (probabilities), `difficulty` (score 0–4), `tier` (choice).
* `responses.parquet` also has `luna-none-r2`, `luna-med-r2` and `luna-high-r2`: a second sample of the luna configs with
  identical settings, for measuring run-to-run noise.

## Configs

| config | model | effort | accuracy | $/1k questions (standard price) |
|---|---|---|---|---|
| luna-none | gpt-6-luna | none | 0.723 | 0.062 |
| luna-med | gpt-6-luna | medium | 0.853 | 0.238 |
| nano-low | gpt-5-nano | low | 0.736 | 0.261 |
| luna-high | gpt-6-luna | high | 0.864 | 0.331 |
| terra-low | gpt-6.1-terra | low | 0.876 | 0.822 |
| sol-low | gpt-6.1-sol | low | 0.902 | 1.817 |
| sol-high | gpt-6.1-sol | high | 0.903 | 3.607 |
| astra-low | gpt-6.2-astra | low | 0.898 | 5.265 |

Sources: MMLU-Pro 700, SuperGPQA 510, MATH-500 500, C-Eval 400, GSM8K 250, ARC-Challenge 150, AIME 90.
Responses API, default sampling, one sample per question, 2026-12-01. Deterministic grading (letter / numeric / `math-verify`).

## Findings

No routing or cascade strategy beat randomly mixing single configs (convex hull) by a significant margin. The oracle
(cheapest correct config) reaches 0.937 at $0.20/1k, so the headroom is large but hard to capture from question text
(AUROC ≈ 0.73). Details and caveats in the GitHub README.

## License

A compilation: each question keeps its source license: MMLU-Pro MIT, SuperGPQA ODC-BY, MATH-500 MIT (from MATH),
GSM8K MIT, AI-MO AIME Apache-2.0, ARC CC BY-SA 4.0, C-Eval CC BY-NC-SA 4.0 (non-commercial).
Our annotations (responses, grades, costs, ratings) are CC BY 4.0. Filter on `source` for a commercially usable subset.

## Caveats

One sample per question (two for the luna configs); public benchmarks may be contaminated (AIME 2022–2024); ~5.6% suspected label noise is flagged, not removed.
