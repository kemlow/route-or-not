"""Grade raw responses against gold answers -> data/graded.jsonl + a summary table.

Grading rules (deterministic, no LLM judge):
  mc      : last 'ANSWER: X' letter (fallback: last standalone option letter) == gold letter
  number  : last 'ANSWER:' value parsed as a number == gold (abs tol 1e-6)
  math    : math_verify equivalence of the 'ANSWER:' expression vs gold; fallback normalized string match
A response that was truncated (status=incomplete) and has no ANSWER line is graded incorrect.
"""
import json, re
from collections import defaultdict
from config import RAW, DATA, cost_usd

try:
    from math_verify import parse, verify
except ImportError:  # pragma: no cover
    parse = verify = None

ANS_RE = re.compile(r"ANSWER\s*[:：]\s*(.+)", re.I)


def extract_answer(text):
    m = ANS_RE.findall(text or "")
    if not m:
        return None
    a = m[-1].strip().strip("*").strip()
    return a


def grade_mc(text, gold):
    a = extract_answer(text)
    if a:
        m = re.match(r"\(?\s*([A-P])\b", a.strip("*` "))
        if m:
            return m.group(1) == gold, m.group(1)
    m = re.findall(r"\b([A-P])\b", (text or "")[-200:])
    pred = m[-1] if m else None
    return pred == gold, pred


def to_num(s):
    s = s.replace(",", "").replace("$", "").replace("\\%", "").replace("%", "").strip().rstrip(".")
    s = re.sub(r"\\(text|mathrm)\{[^}]*\}", "", s)
    m = re.search(r"-?\d+(?:\.\d+)?(?:/\d+)?", s)
    if not m:
        return None
    v = m.group(0)
    if "/" in v:
        n, d = v.split("/")
        return float(n) / float(d)
    return float(v)


def grade_number(text, gold):
    a = extract_answer(text)
    if a is None:
        return False, None
    v = to_num(a)
    return (v is not None and abs(v - float(gold)) < 1e-6), a


def norm(s):
    s = s.replace(" ", "").replace("\\left", "").replace("\\right", "").replace("\\!", "").replace("$", "")
    s = s.replace("dfrac", "frac").replace("tfrac", "frac").replace("^\\circ", "").replace("^{\\circ}", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    return s.rstrip(".")


def grade_math(text, gold):
    a = extract_answer(text)
    if a is None:
        return False, None
    if norm(a) == norm(gold):
        return True, a
    if verify is not None:
        try:
            g, p = parse(f"${gold}$", parsing_timeout=None), parse(f"${a}$", parsing_timeout=None)
            if g and p and verify(g, p, timeout_seconds=None):
                return True, a
        except Exception:
            pass
    return False, a


GRADERS = dict(mc=grade_mc, number=grade_number, math=grade_math)


def main():
    prompts = {json.loads(l)["id"]: json.loads(l) for l in (DATA / "prompts.jsonl").open(encoding="utf-8")}
    out = (DATA / "graded.jsonl").open("w", encoding="utf-8")
    summary = defaultdict(lambda: [0, 0, 0.0, 0])
    for p in sorted(RAW.glob("*.jsonl")):
        for l in p.open(encoding="utf-8"):
            r = json.loads(l)
            q = prompts[r["id"]]
            ok, pred = GRADERS[q["answer_type"]](r["output_text"], q["gold"])
            g = dict(id=r["id"], config=r["config"], source=q["source"], correct=bool(ok), pred=pred, gold=q["gold"],
                     cost_usd=r["cost_usd"],  # as billed (flex where it was served)
                     cost_std_usd=cost_usd(r["model"], "default", r["input_tokens"], r["cached_tokens"], r["output_tokens"]), output_tokens=r["output_tokens"], reasoning_tokens=r["reasoning_tokens"],
                     latency_s=r["latency_s"], status=r["status"], tier_used=r["tier_used"])
            out.write(json.dumps(g, ensure_ascii=False) + "\n")
            s = summary[r["config"]]
            s[0] += ok; s[1] += 1; s[2] += r["cost_usd"]; s[3] += r["status"] != "completed"
    out.close()
    print(f"{'config':<11}{'n':>6}{'acc':>8}{'cost$':>9}{'$/1k q':>9}{'trunc':>7}")
    for c, (k, n, cost, tr) in summary.items():
        print(f"{c:<11}{n:>6}{k/n:>8.3f}{cost:>9.3f}{1000*cost/n:>9.2f}{tr:>7}")
    print(f"TOTAL SPENT ${sum(v[2] for v in summary.values()):.3f}")


if __name__ == "__main__":
    main()
