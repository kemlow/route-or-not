"""Query every prompt with one or more model configs. Resumable, budget-guarded.

    python scripts/run_models.py --configs nano-low luna-none --limit 100 --budget 27

* Results are appended to data/raw/<config>.jsonl (one line per successful call).
* Re-running skips ids that already have a successful row, so the script is safe to interrupt.
* The total spend across ALL configs (computed from recorded token usage and the official price
  table) is checked before every request; no new request starts once `--budget` would be exceeded.
"""
import argparse, asyncio, json, random, time
from openai import AsyncOpenAI, RateLimitError, APIConnectionError, APITimeoutError, InternalServerError, BadRequestError
from config import CONFIGS, INSTRUCTIONS, RAW, DATA, cost_usd, is_hard

RAW.mkdir(parents=True, exist_ok=True)


def load_jsonl(p):
    return [json.loads(l) for l in p.open(encoding="utf-8")] if p.exists() else []


def total_spent():
    return sum(r["cost_usd"] for d in (RAW, DATA / "judge") for p in d.glob("*.jsonl") for r in load_jsonl(p))


class Ledger:
    def __init__(self, budget):
        self.budget, self.spent, self.inflight = budget, total_spent(), 0.0
        self.lock = asyncio.Lock()

    async def reserve(self, est):
        async with self.lock:
            if self.spent + self.inflight + est > self.budget:
                return False
            self.inflight += est
            return True

    async def settle(self, est, actual):
        async with self.lock:
            self.inflight -= est
            self.spent += actual


async def call(client, cfg, prompt, instructions=None):
    tier = cfg["tier"]
    for attempt in range(8):
        t0 = time.time()
        try:
            r = await client.responses.create(
                model=cfg["model"], instructions=instructions or INSTRUCTIONS[prompt["answer_type"]], input=prompt["prompt"],
                reasoning={"effort": cfg["effort"]}, max_output_tokens=cfg["max_out"],
                service_tier=tier, store=False, timeout=900)
            return r, time.time() - t0, tier
        except RateLimitError as e:
            if tier == "flex" and "Flex processing" in str(e):
                tier = "default"          # flex capacity unavailable -> standard processing
                continue
            await asyncio.sleep(min(60, 2 ** attempt + random.random()))
        except (APIConnectionError, APITimeoutError, InternalServerError):
            await asyncio.sleep(min(60, 2 ** attempt + random.random()))
    raise RuntimeError("retries exhausted")


async def run_config(name, prompts, ledger, client, conc, est_cost):
    cfg = CONFIGS[name]
    out = RAW / f"{name}.jsonl"
    done = {r["id"] for r in load_jsonl(out)}
    todo = [p for p in prompts if p["id"] not in done]
    sem, f = asyncio.Semaphore(conc), out.open("a", encoding="utf-8")
    stats = dict(ok=0, err=0, skipped_budget=0)

    async def one(p):
        async with sem:
            if not await ledger.reserve(est_cost):
                stats["skipped_budget"] += 1
                return
            actual = 0.0
            try:
                r, dt, tier_req = await call(client, cfg, p)
                u = r.usage
                cached = u.input_tokens_details.cached_tokens or 0
                tier_used = r.service_tier or tier_req
                actual = cost_usd(cfg["model"], tier_used, u.input_tokens, cached, u.output_tokens)
                rec = dict(id=p["id"], config=name, model=cfg["model"], model_snapshot=r.model,
                           effort=cfg["effort"], tier_used=tier_used, status=r.status,
                           incomplete_reason=getattr(r.incomplete_details, "reason", None) if r.incomplete_details else None,
                           output_text=r.output_text, input_tokens=u.input_tokens, cached_tokens=cached,
                           output_tokens=u.output_tokens, reasoning_tokens=u.output_tokens_details.reasoning_tokens,
                           cost_usd=actual, latency_s=round(dt, 2), created_at=r.created_at)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
                stats["ok"] += 1
            except BadRequestError as e:
                stats["err"] += 1
                with (DATA / "errors.jsonl").open("a", encoding="utf-8") as ef:
                    ef.write(json.dumps(dict(id=p["id"], config=name, error=str(e)[:500])) + "\n")
            except Exception as e:
                stats["err"] += 1
                with (DATA / "errors.jsonl").open("a", encoding="utf-8") as ef:
                    ef.write(json.dumps(dict(id=p["id"], config=name, error=repr(e)[:500])) + "\n")
            finally:
                await ledger.settle(est_cost, actual)

    t0 = time.time()
    await asyncio.gather(*(one(p) for p in todo))
    f.close()
    print(f"[{name}] todo={len(todo)} {stats} {time.time()-t0:.0f}s  total_spent=${ledger.spent:.3f}", flush=True)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N prompts (file is pre-shuffled)")
    ap.add_argument("--budget", type=float, required=True, help="hard cap on TOTAL spend across all configs (USD)")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--est-cost", type=float, default=None,
                    help="per-request reservation (USD) for the budget guard; default = 1.5k in + 3k out at list price")
    ap.add_argument("--subset", choices=["all", "hard"], default="all")
    a = ap.parse_args()
    prompts = load_jsonl(DATA / "prompts.jsonl")
    if a.subset == "hard":
        prompts = [p for p in prompts if is_hard(p)]
    prompts = prompts[: a.limit]
    ledger = Ledger(a.budget)
    print(f"start: spent so far ${ledger.spent:.3f}, budget ${a.budget}", flush=True)
    client = AsyncOpenAI(max_retries=0)
    await asyncio.gather(*(run_config(n, prompts, ledger, client, a.concurrency,
                                      a.est_cost or cost_usd(CONFIGS[n]["model"], "default", 1500, 0, 3000))
                           for n in a.configs))


if __name__ == "__main__":
    asyncio.run(main())
