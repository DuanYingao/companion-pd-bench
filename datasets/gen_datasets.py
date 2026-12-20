"""Export the synthetic datasets used by the workloads as JSONL for inspection / reuse.

  python datasets/gen_datasets.py --tokenizer Qwen/Qwen2.5-1.5B-Instruct   (or --tokenizer mock)
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import data  # noqa: E402
from benchmark.tokenizer import get_tokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tokenizer", default="mock")
ap.add_argument("--n", type=int, default=20)
a = ap.parse_args()
tok = get_tokenizer(a.tokenizer)
rng = random.Random(0)
out = Path(__file__).parent
with open(out / "characters.jsonl", "w") as f:
    for tokens in (128, 512, 1024):
        for _ in range(a.n):
            name, text = data.make_character(tok, tokens, rng)
            f.write(json.dumps({"name": name, "persona_tokens": tokens, "system_prompt": text}) + "\n")
with open(out / "memories.jsonl", "w") as f:
    for i in range(a.n):
        f.write(json.dumps({"user": i, "items": data.make_memory_items(rng, 512, tok)}) + "\n")
with open(out / "conversations.jsonl", "w") as f:
    for i in range(a.n):
        f.write(json.dumps({"conv": i, "turns": [{"user": data.user_message(tok, rng, 40),
                                                  "assistant": data.assistant_message(tok, rng, 130)} for _ in range(10)]}) + "\n")
print("wrote characters.jsonl, memories.jsonl, conversations.jsonl")
