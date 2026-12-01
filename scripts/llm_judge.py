"""LLM-as-router baseline: ask an LLM to rate question difficulty (1-10) WITHOUT answering it.

    python scripts/llm_judge.py --judge luna-none --budget 29

Results -> data/judge/<judge>.jsonl with {id, difficulty, cost_usd, ...}. The rating is later used as a
single feature for routing (higher difficulty -> stronger config), see scripts/cascade_eval.py.
"""
import argparse, asyncio, json, re, time
from openai import AsyncOpenAI
import run_models as rm
from config import CONFIGS, DATA, cost_usd

JUDGE_INSTR = (
    "You are the routing component of an LLM system. You will see a question that will later be answered by "
    "another model. Do NOT answer it. Estimate how hard it is for an AI model to answer correctly, on a scale "
    "from 1 (trivial: any small model gets it right) to 10 (extremely hard: even the strongest frontier model "
    "with long reasoning often fails). Reply with only the integer.")
OUT = DATA / "judge"
OUT.mkdir(exist_ok=True)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True, choices=list(CONFIGS))
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--concurrency", type=int, default=24)
    a = ap.parse_args()
    cfg = CONFIGS[a.judge]
    prompts = rm.load_jsonl(DATA / "prompts.jsonl")
    out = OUT / f"{a.judge}.jsonl"
    done = {r["id"] for r in rm.load_jsonl(out)}
    spent0 = rm.total_spent() + sum(r["cost_usd"] for p in OUT.glob("*.jsonl") for r in rm.load_jsonl(p))
    ledger = rm.Ledger(a.budget); ledger.spent = spent0
    print(f"start: spent so far ${spent0:.3f}", flush=True)
    client, sem, f = AsyncOpenAI(max_retries=0), asyncio.Semaphore(a.concurrency), out.open("a", encoding="utf-8")
    est = cost_usd(cfg["model"], "default", 1500, 0, 1000)
    jcfg = dict(cfg, max_out=2000)

    async def one(p):
        async with sem:
            if not await ledger.reserve(est):
                return
            actual = 0.0
            try:
                r, dt, tier = await rm.call(client, jcfg, p, instructions=JUDGE_INSTR)
                u = r.usage
                cached = u.input_tokens_details.cached_tokens or 0
                actual = cost_usd(cfg["model"], r.service_tier or tier, u.input_tokens, cached, u.output_tokens)
                m = re.search(r"\d+", r.output_text or "")
                f.write(json.dumps(dict(id=p["id"], judge=a.judge, model=cfg["model"], effort=cfg["effort"],
                                        difficulty=int(m.group()) if m else None, raw=r.output_text,
                                        cost_usd=actual, output_tokens=u.output_tokens), ensure_ascii=False) + "\n")
                f.flush()
            except Exception as e:
                with (DATA / "errors.jsonl").open("a", encoding="utf-8") as ef:
                    ef.write(json.dumps(dict(id=p["id"], config="judge:" + a.judge, error=repr(e)[:500])) + "\n")
            finally:
                await ledger.settle(est, actual)

    t0 = time.time()
    await asyncio.gather(*(one(p) for p in prompts if p["id"] not in done))
    print(f"[judge {a.judge}] done in {time.time()-t0:.0f}s, total_spent=${ledger.spent:.3f}")


if __name__ == "__main__":
    asyncio.run(main())
