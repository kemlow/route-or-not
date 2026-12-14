# route-or-not

Does it pay to route questions between cheap and expensive LLMs? I measured it on OpenAI's current lineup
(`gpt-6-luna`, `gpt-6.1-terra`, `gpt-6.1-sol`, `gpt-6.2-astra` and `gpt-5-nano`, at different reasoning efforts) using
2,600 questions with checkable answers, and trained a small router that runs on a laptop CPU.

Short answer: not on this kind of traffic. OpenAI's price ladder is already smooth enough that randomly mixing two
neighbouring models does about as well as every router I tried, including OpenAI's own Decisions API. There is a lot
of headroom in principle (an oracle reaches higher accuracy at a quarter of the cost), but predicting *which* questions
a cheap model will miss turned out to be the hard part.

[中文说明](README_zh.md) · [dataset on Hugging Face](https://huggingface.co/datasets/kemlow/route-or-not)

![routing strategies vs. cost](figures/standard_price/strategies.png)

## What's in the repo

| path | |
|---|---|
| `data/prompts.jsonl` | the 2,600 questions |
| `data/raw/` | every model response: full text, token counts, latency, cost |
| `data/graded.jsonl` | grades for every response |
| `data/judge/`, `data/decisions/` | difficulty ratings from two LLM judges and from OpenAI's Decisions API |
| `scripts/` | the whole pipeline, from building the question set to the plots |
| `results/`, `figures/` | everything the numbers below come from (`standard_price/` = all calls re-priced at the standard tier) |
| `tiny_router.py`, `router/` | the router: multilingual-e5-small + one logistic regression per config, ~20 ms per question on CPU |
| `release/` | the same data as parquet/csv, also on [Hugging Face](https://huggingface.co/datasets/kemlow/route-or-not) |

## Setup

**Questions.** A fixed random mix (seed 0) chosen to cover easy to very hard, English and Chinese:

| source | n | answer | notes |
|---|---|---|---|
| GSM8K | 250 | number | grade-school math |
| ARC-Challenge | 150 | multiple choice (4) | science QA |
| C-Eval (val) | 400 | multiple choice (4) | Chinese exams, 52 subjects |
| MMLU-Pro | 700 | multiple choice (10) | 50 per category |
| SuperGPQA | 510 | multiple choice (up to 10) | stratified by its easy / middle / hard label |
| MATH-500 | 500 | expression | levels 1 to 5 |
| AIME 2022-2024 | 90 | number | |

**Configs.** Responses API, default sampling, one sample per question, the same instruction for every model
("...finish with a final line `ANSWER: X`"). All runs on 2026-12-01.

| config | model | reasoning | accuracy | $ / 1k questions (standard price) | mean output tokens |
|---|---|---|---|---|---|
| luna-none | gpt-6-luna | none | 0.723 | 0.06 | 88 |
| luna-med | gpt-6-luna | medium | 0.853 | 0.24 | 440 |
| nano-low | gpt-5-nano | low | 0.736 | 0.26 | 630 |
| luna-high | gpt-6-luna | high | 0.864 | 0.33 | 627 |
| terra-low | gpt-6.1-terra | low | 0.876 | 0.82 | 129 |
| sol-low | gpt-6.1-sol | low | 0.902 | 1.82 | 146 |
| sol-high | gpt-6.1-sol | high | 0.903 | 3.61 | 325 |
| astra-low | gpt-6.2-astra | low | 0.898 | 5.27 | 96 |

Prices are from OpenAI's pricing page on 2026-12-01 (`scripts/config.py`). terra and sol were requested on the flex
tier (half price), but flex capacity came and went: sol got it every time, terra only 19% of the time. To keep the
comparison fair, the tables below re-price every call at the standard tier. The billed-cost versions are in
`results/` and lead to the same conclusions.

**Grading** (`scripts/grade.py`) uses no LLM judge. It reads the last `ANSWER:` line, then compares option letters,
numbers, or, for MATH, normalized strings followed by a symbolic check with
[math-verify](https://github.com/huggingface/Math-Verify). No response hit the output-token limit.

**Budget.** Every request goes through a budget check computed from recorded token usage
(`scripts/run_models.py`). The whole study cost $30.51 at list prices; the actual bill was about 3% lower.

## Results

### The cheap end is very good

`luna` with medium reasoning gets 0.853 for $0.24 per 1,000 questions. Going all the way to `sol` buys five more
points for 7.6x the price, and the most expensive config (`astra-low`) is not more accurate than `sol-low`. On 60% of
the questions *every* config is right; on 6% none is. So routing is only about the remaining third.

![accuracy by benchmark](figures/accuracy_by_source.png)

### Routers vs. mixing two models

Every learned strategy is evaluated on 5 stratified 75/25 splits, with hyper-parameters picked by 5-fold CV inside
the training part. A router predicts P(correct) for each config and picks `argmax P - λ·cost`; sweeping λ gives a
cost/accuracy curve. The baseline that matters is the **hull**: the best you can do by sending a random fraction of
traffic to one config and the rest to another. A router is only useful if its curve sits above the hull.

Two numbers per strategy: the average distance to the hull over the cost range (accuracy points, mean ± std over
splits), and the cost needed to reach 99% of the best single config's accuracy, relative to that config's cost.

| strategy | sees | AUROC | vs. hull (pts) | cost for 99% of best |
|---|---|---|---|---|
| hull (random mix of two configs) | nothing | | 0 | 0.50 |
| prior (always the same choice for a given λ) | nothing | | −2.50 ± 0.28 | 0.62 |
| **tiny router** (e5-small + LogReg, the one in `router/`) | question | 0.732 | −0.44 ± 0.14 | 0.58 |
| kNN on e5-small | question | 0.720 | −0.35 ± 0.19 | 0.58 |
| LogReg on `text-embedding-3-small` | question | 0.748 | −0.43 ± 0.18 | 0.57 |
| source prior (knows which benchmark) | benchmark name | 0.764 | −0.41 ± 0.22 | 0.33 |
| LLM judge, `luna` rates difficulty 1-10 | question | 0.636 | −1.18 ± 0.54 | 0.85 (4/5 splits) |
| LLM judge, `terra` rates difficulty 1-10 | question | 0.741 | −1.62 ± 0.51 | 0.97 |
| learned cascade: run luna-none + luna-med, then LogReg | question + 2 answers | | −0.30 ± 0.14 | 0.55 |

AUROC is how well the strategy's scores separate right from wrong answers, averaged over configs. The text signal is
real but weak: a 100M-parameter local model (0.732) is about as good as asking `terra` (0.741), and simply knowing
which benchmark a question came from beats both. None of it is strong enough to get above the hull.

### Cascades

A cascade runs two cheap configs first and accepts their answer if they agree, otherwise it escalates. Agreement is a
genuinely strong signal: `luna-none` and `luna-high` agree on 75% of questions and are then right 90.2% of the time
(as good as `sol-low`), while on the other 25% `luna-none` is right only 18.8% of the time.

Cascades need no training, so I evaluated them on all questions with a paired bootstrap (2,000 resamples,
`scripts/bootstrap_cascade.py`):

| cascade | accuracy | $ / 1k | vs. hull at the same cost (pts), 95% CI |
|---|---|---|---|
| luna-med + luna-high → sol-low | 0.880 | 0.82 | +0.26 [−0.40, +0.78] |
| luna-med + luna-high → terra-low | 0.873 | 0.69 | −0.08 [−0.60, +0.40] |
| luna-none + luna-med → sol-low | 0.881 | 1.08 | −0.32 [−0.99, +0.28] |

The best one is slightly above the hull, but the interval includes zero. At billed prices (sol on flex) all of them
are significantly below.

### OpenAI's Decisions API

OpenAI, Perplexity and Google all shipped dedicated "decision models" this autumn. OpenAI's
[Decisions API](https://developers.openai.com/api/docs/guides/decisions) runs on `gpt-6-luna` and only charges for
input tokens, so I ran it on every question ($0.25 in total, 0.29 s median latency, no refusals). Each request asked
five things about the question, without showing any answer: `small_ok` (would a small model with no reasoning get it
right?), `needs_reasoning`, `flawed`, a 5-level `difficulty` score, and a `tier` choice between small-fast,
small-reasoning, large-fast and large-reasoning (`scripts/run_decisions.py`, `scripts/decisions_eval.py`).

| strategy | AUROC | vs. hull (pts) | cost for 99% of best |
|---|---|---|---|
| tiny router (local, free) | 0.732 | −0.44 ± 0.14 | 0.58 |
| Decisions `small_ok`, zero-shot | 0.661 | | |
| Decisions `difficulty`, zero-shot | 0.667 | | |
| Decisions `needs_reasoning`, zero-shot | 0.502 | | |
| use the `tier` choice directly | | −8.37 ± 0.52 | |
| threshold on `small_ok` | | −1.45 ± 0.37 | 0.92 |
| LogReg on the five Decisions outputs | 0.718 | −2.10 ± 0.35 | 0.60 |
| tiny router + Decisions outputs | 0.764 | −2.15 ± 0.08 | 0.66 |
| same, if the decision call were free | 0.764 | −0.43 ± 0.15 | 0.62 |

Zero-shot it is worse than the local router at spotting hard questions, and `needs_reasoning` carries no signal at
all. Used directly, the `tier` choice sends 86% of questions to the smallest model and ends up at 0.774 accuracy,
eight points below what `luna-med` alone gets for the same money. Its outputs do add information (AUROC 0.732 →
0.764 when combined with the local features), but one decision call costs $0.10 per 1,000 questions, more than having
`luna-none` just answer. When the cheapest answer costs six cents, the decision itself has to be nearly free, which
is the argument for a small local model. `flawed` weakly picks out the suspected label errors below (AUROC 0.64).

![Decisions API vs. local router](figures/standard_price/decisions_vs_local.png)

### How noisy is one sample?

To check how much of a one- or two-point gap is noise, I ran the three luna configs a second time with identical
settings (`scripts/replicate_eval.py`):

| config | run 1 | run 2 | difference (95% CI) | questions that flip | runs agree | accuracy when they agree / disagree |
|---|---|---|---|---|---|---|
| luna-none | 0.723 | 0.740 | −1.7 [−3.0, −0.5] | 10.7% | 77.5% | 0.846 / 0.301 |
| luna-med | 0.853 | 0.855 | −0.1 [−1.0, +0.7] | 4.8% | 90.9% | 0.883 / 0.559 |
| luna-high | 0.864 | 0.862 | +0.2 [−0.6, +1.0] | 4.4% | 90.7% | 0.890 / 0.610 |

Even with nothing changed, `luna-none` moved by a significant 1.7 points, so differences of that size between
configs in this study should not be over-read. Agreement between *different* settings is a better escalation
signal than asking the same setting twice (0.902 vs. 0.846 accuracy when they agree).

### The hardest questions

On 123 random questions from the hard end (AIME, MATH level 5, SuperGPQA hard), `astra` with high reasoning reached
0.829 at $22 per 1,000 questions, against 0.821 for `sol-low` at $2.15. Ten times the price for a difference well
within noise. (This run was cut short by the budget guard; the 123 are a random subset because the question file is
shuffled.)

### Label noise

On 145 questions (5.6%, mostly SuperGPQA and MMLU-Pro) the four strongest configs all pick the same option and it is
not the gold one. Looking at a few by hand, the gold labels are often simply wrong (one asks for a film's director and
none of the options is correct). They are flagged as `noise_suspect` in the release files rather than removed, and
cap realistic accuracy at around 0.94.

## Using the router

```bash
pip install -r requirements.txt
python tiny_router.py 'Let $p(x)$ be a monic polynomial of degree 4 such that p(1)=17, p(2)=34, p(3)=51. Find p(0)+p(4).' --lam 300
```
```json
{"config": "luna-med", "model": "gpt-6-luna", "reasoning_effort": "medium", "p_correct": 0.965, ...}
```

`--lam` is how much accuracy (0-1) you would give up to save $1 per question; 0 means always maximise accuracy.
Given the results above, treat it as a difficulty estimator for benchmark-style questions rather than a money saver,
and don't expect it to transfer to chat or coding traffic.

## Reproducing

Everything after the API calls runs from the committed data, no key needed:

```bash
pip install -r requirements.txt
python scripts/grade.py
python scripts/router_eval.py
python scripts/cascade_eval.py
python scripts/bootstrap_cascade.py
python scripts/decisions_eval.py
python scripts/replicate_eval.py
COST_FIELD=cost_std_usd python scripts/router_eval.py    # same for cascade_eval / decisions_eval
python scripts/train_router.py
python scripts/export_release.py
pytest tests
```

To collect new responses (`OPENAI_API_KEY` set; `--budget` is a hard cap on total spend):

```bash
python scripts/build_prompts.py
python scripts/run_models.py --configs nano-low luna-none luna-med luna-high terra-low sol-low sol-high astra-low --budget 27
python scripts/run_models.py --configs astra-high --subset hard --budget 29.5
python scripts/llm_judge.py --judge luna-none --budget 29
python scripts/run_decisions.py --max-extra 0.5
python scripts/embed.py
```

`python scripts/export_release.py` rebuilds `release/`, which is what the Hugging Face dataset contains.

## Limitations

- One sample per question for the main matrix, and the replicate run shows that matters at the 1-2 point level.
- The benchmarks are public. Near-perfect AIME scores for small models (0.97 for luna-med) look like memorisation.
- Only checkable QA. Chat, code and agent traffic look very different, and the routers are trained and tested on the
  same seven sources (random splits), which flatters them if anything.
- One prompt template for all models. `low` reasoning on the larger models produced very short reasoning
  (about 100-150 output tokens).
- Model aliases like `gpt-6-luna` can change behind the same name; prices are as of 2026-12-01.
- The hull is built from test-split results, which slightly favours the hull.

## License

Code is MIT. The annotations I produced (responses, grades, costs, ratings, router weights) are CC BY 4.0. The
questions keep their original licenses: MMLU-Pro (MIT), SuperGPQA (ODC-BY), MATH-500 (MIT, from MATH), GSM8K (MIT),
AI-MO AIME validation (Apache-2.0), ARC (CC BY-SA 4.0) and C-Eval (CC BY-NC-SA 4.0, non-commercial). Filter on
`source` if you need a commercially usable subset.

## Related work

RouterBench ([arXiv:2403.12031](https://arxiv.org/abs/2403.12031)) and LLMRouterBench
([arXiv:2601.07206](https://arxiv.org/abs/2601.07206)), whose main finding (most routers don't beat a good single model)
this repeats on newer models; RouteLLM; RouterArena; FrugalGPT-style cascades.
