"""Embed every prompt with (a) a small local multilingual encoder and (b) OpenAI text-embedding-3-small.

Saves float32 arrays aligned with data/prompts.jsonl order:
    data/emb/e5small.npy   (local, 384-d)   -- this is what the shipped router uses
    data/emb/oai3small.npy (API, 1536-d)    -- comparison only
"""
import json, sys
import numpy as np
from config import DATA

EMB = DATA / "emb"
EMB.mkdir(exist_ok=True)
prompts = [json.loads(l) for l in (DATA / "prompts.jsonl").open(encoding="utf-8")]
texts = [p["prompt"] for p in prompts]

which = sys.argv[1:] or ["e5small", "oai3small"]

if "e5small" in which:
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("intfloat/multilingual-e5-small", device="cpu")
    m.max_seq_length = 512
    X = m.encode(["query: " + t for t in texts], batch_size=32, normalize_embeddings=True, show_progress_bar=True)
    np.save(EMB / "e5small.npy", X.astype(np.float32))
    print("e5small", X.shape)

if "oai3small" in which:
    from openai import OpenAI
    c, out = OpenAI(), []
    for i in range(0, len(texts), 256):
        r = c.embeddings.create(model="text-embedding-3-small", input=[t[:8000] for t in texts[i:i + 256]])
        out += [d.embedding for d in r.data]
    X = np.array(out, dtype=np.float32)
    np.save(EMB / "oai3small.npy", X)
    print("oai3small", X.shape)
