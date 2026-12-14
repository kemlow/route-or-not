"""Query OpenAI's Decisions API (POST /v1/decisions, gpt-6-luna) as an industry "decision model" baseline.

One request per benchmark question, five decision questions per request (see QUESTIONS). The question text is
passed as `input`; the decision model never sees answers or gold labels.
Pricing: $0.10 / 1M input tokens, output free (developers.openai.com/api/docs/pricing, 2026-12-01).

    python scripts/run_decisions.py --max-extra 0.5
Output: data/decisions/luna-decisions.jsonl
"""
import argparse, asyncio, json, random, time
from openai import AsyncOpenAI, RateLimitError, APIConnectionError, APITimeoutError, InternalServerError
import run_models as rm
from config import DATA

PRICE_IN, PRICE_CACHED = 0.10, 0.01
QUESTIONS = [
    {"type": "predicate", "name": "small_ok",
     "instructions": "Would a small, fast language model answering immediately without any step-by-step reasoning "
                     "get this question exactly right?"},
    {"type": "predicate", "name": "needs_reasoning",
     "instructions": "Does answering this question correctly require careful multi-step reasoning or calculation?"},
    {"type": "predicate", "name": "flawed",
     "instructions": "Is this question flawed: ambiguous, factually wrong, or (if it is multiple choice) missing "
                     "the correct option among the choices?"},
    {"type": "score", "name": "difficulty",
     "instructions": "How hard is this question for an AI language model to answer correctly?",
     "levels": [{"label": "trivial", "description": "Any small model gets it right instantly."},
                {"label": "easy", "description": "Small models usually get it right."},
                {"label": "moderate", "description": "Needs a capable model or some reasoning."},
                {"label": "hard", "description": "Needs a strong model with careful reasoning."},
                {"label": "very hard", "description": "Even the strongest models with long reasoning often fail."}]},
    {"type": "choice", "name": "tier",
     "instructions": "Which model tier should answer this question to get it right at the lowest cost?",
     "choices": [{"value": "small-fast", "description": "Small cheap model, no reasoning. Cheapest."},
                 {"value": "small-reasoning", "description": "Small cheap model with step-by-step reasoning. ~4x cost."},
                 {"value": "large-fast", "description": "Large frontier model, little reasoning. ~30x cost."},
                 {"value": "large-reasoning", "description": "Large frontier model with long reasoning. ~60x cost."}]},
]
OUT = DATA / "decisions"
OUT.mkdir(exist_ok=True)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-extra", type=float, required=True, help="max additional USD this run may spend")
    ap.add_argument("--concurrency", type=int, default=16)
    a = ap.parse_args()
    out = OUT / "luna-decisions.jsonl"
    prompts = rm.load_jsonl(DATA / "prompts.jsonl")
    done = {r["id"] for r in rm.load_jsonl(out)}
    client, sem, f = AsyncOpenAI(max_retries=0), asyncio.Semaphore(a.concurrency), out.open("a", encoding="utf-8")
    spent, lock, est = 0.0, asyncio.Lock(), 0.0005
    inflight = 0.0

    async def one(p):
        nonlocal spent, inflight
        async with sem:
            async with lock:
                if spent + inflight + est > a.max_extra:
                    return
                inflight += est
            actual = 0.0
            try:
                for attempt in range(8):
                    t0 = time.time()
                    try:
                        r = await client.decisions.create(model="gpt-6-luna", input=p["prompt"], questions=QUESTIONS, timeout=120)
                        break
                    except (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError):
                        await asyncio.sleep(min(60, 2 ** attempt + random.random()))
                else:
                    raise RuntimeError("retries exhausted")
                u = r.usage
                cached = (u.input_tokens_details.cached_tokens or 0) if u.input_tokens_details else 0
                actual = ((u.input_tokens - cached) * PRICE_IN + cached * PRICE_CACHED) / 1e6
                f.write(json.dumps(dict(id=p["id"], model=r.model, answers=[x.model_dump() for x in r.answers],
                                        input_tokens=u.input_tokens, cached_tokens=cached, cost_usd=actual,
                                        latency_s=round(time.time() - t0, 2)), ensure_ascii=False) + "\n")
                f.flush()
            except Exception as e:
                with (DATA / "errors.jsonl").open("a", encoding="utf-8") as ef:
                    ef.write(json.dumps(dict(id=p["id"], config="decisions:gpt-6-luna", error=repr(e)[:500])) + "\n")
            finally:
                async with lock:
                    inflight -= est
                    spent += actual

    t0 = time.time()
    await asyncio.gather(*(one(p) for p in prompts if p["id"] not in done))
    print(f"[decisions] {time.time()-t0:.0f}s, this run spent ${spent:.4f}")


if __name__ == "__main__":
    asyncio.run(main())
