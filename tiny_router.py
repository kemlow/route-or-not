"""tiny_router: decide which OpenAI model + reasoning effort to send a question to. Runs on CPU.

    python tiny_router.py "What is the derivative of x^3 sin x?" --lam 300
    python tiny_router.py --interactive

`lam` = how many accuracy points (0-1 scale) you are willing to give up to save $1 per question.
lam=0 -> always maximise predicted accuracy; large lam -> prefer cheap configs.
Typical useful range: 30 .. 3000.
"""
import argparse, json, re
from pathlib import Path
import joblib, numpy as np

HERE = Path(__file__).resolve().parent / "router"


class TinyRouter:
    def __init__(self, path=HERE):
        from sentence_transformers import SentenceTransformer
        self.meta = json.loads((Path(path) / "meta.json").read_text())
        self.heads = joblib.load(Path(path) / "heads.joblib")
        self.enc = SentenceTransformer(self.meta["encoder"], device="cpu")
        self.configs = self.meta["configs"]
        self.cost = np.array([self.meta["mean_cost_usd"][c] for c in self.configs])

    @staticmethod
    def _hand(t, lang_zh):
        return np.array([np.log1p(len(t)), min(len(re.findall(r"\$|\\frac|\^", t)), 30) / 30,
                         min(len(re.findall(r"\d", t)), 100) / 100, float(lang_zh), float("\nA. " in t)])

    def predict(self, question):
        zh = bool(re.search(r"[一-鿿]", question))
        e = self.enc.encode([self.meta["encoder_prefix"] + question], normalize_embeddings=True)[0]
        x = np.r_[e, self._hand(question, zh)][None, :]
        return np.array([v if t == "const" else v.predict_proba(x)[0, 1] for t, v in self.heads])

    def route(self, question, lam=300.0):
        p = self.predict(question)
        j = int(np.argmax(p - lam * self.cost))
        c = self.configs[j]
        return dict(config=c, **self.meta["config_details"][c], p_correct=round(float(p[j]), 3),
                    expected_cost_usd=round(float(self.cost[j]), 6),
                    all={k: round(float(v), 3) for k, v in zip(self.configs, p)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--lam", type=float, default=300.0)
    ap.add_argument("--interactive", action="store_true")
    a = ap.parse_args()
    r = TinyRouter()
    if a.interactive:
        while True:
            q = input("question> ").strip()
            if q:
                print(json.dumps(r.route(q, a.lam), ensure_ascii=False, indent=1))
    else:
        print(json.dumps(r.route(a.question, a.lam), ensure_ascii=False, indent=1))
