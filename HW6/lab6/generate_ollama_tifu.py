"""Generate summaries for TIFU validation JSONL using a local Ollama model.

Input JSONL: each line is a dict containing one of the following for context:
- top-level keys: "selftext_without_tldr", "context", "article", "dialogue"
- or in "instance": same keys
Output CSV columns: id, summary
"""

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, Iterable, Optional

from tqdm import tqdm
import ollama  # pip install ollama


SYSTEM_PROMPT = "你是一名精簡且忠實的摘要助手，請用1-3句中文總結文章，不要捏造。"
USER_TEMPLATE = "文章：\n{context}\n\n請生成摘要："


def read_jsonl(path: Path, max_samples: Optional[int] = None) -> Iterable[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)
            if max_samples is not None and i + 1 >= max_samples:
                break


def write_csv(path: Path, rows: Iterable[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "summary"])
        writer.writerows([[row["id"], row["summary"]] for row in rows])


def extract_context(record: Dict[str, str]) -> str:
    # top-level
    for key in ("selftext_without_tldr", "context", "article", "dialogue"):
        if isinstance(record.get(key), str):
            return record[key]
    # in instance
    instance = record.get("instance")
    if isinstance(instance, dict):
        for key in ("selftext_without_tldr", "context", "article", "dialogue"):
            val = instance.get(key)
            if isinstance(val, str):
                return val
    return ""


def extract_id(record: Dict[str, str], fallback_idx: int) -> str:
    for key in ("id", "url"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    instance = record.get("instance")
    if isinstance(instance, dict):
        for key in ("id", "url"):
            val = instance.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return f"sample_{fallback_idx}"


def generate_summary(model: str, context: str, num_predict: Optional[int] = 128) -> str:
    prompt = USER_TEMPLATE.format(context=context.strip())
    options = {"temperature": 0.2}
    if num_predict is not None:
        options["num_predict"] = num_predict
    resp = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        options=options,
        stream=False,
    )
    return resp.get("message", {}).get("content", "").strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate summaries for TIFU validation JSONL via Ollama.")
    parser.add_argument("--input", type=Path, default=Path("dataset/tifu/tifu_val.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("runs/ollama_tifu_val.csv"))
    parser.add_argument("--model", type=str, default="deepseek-r1:8b", help="Ollama model name")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap for quick test")
    parser.add_argument("--num-predict", type=int, default=128, help="Max tokens to generate (None=unlimited)")
    parser.add_argument(
        "--parallel",
        type=int,
        default=3,
        help="Set OLLAMA_NUM_PARALLEL (only affects internal concurrency)",
    )
    args = parser.parse_args()

    os.environ["OLLAMA_NUM_PARALLEL"] = str(args.parallel)

    outputs = []
    for idx, rec in enumerate(tqdm(read_jsonl(args.input, args.max_samples), desc="generating")):
        context = extract_context(rec)
        rid = extract_id(rec, idx)
        summary = generate_summary(args.model, context, num_predict=args.num_predict)
        outputs.append({"id": rid, "summary": summary})

    write_csv(args.output, outputs)
    print(f"Wrote {len(outputs)} rows to {args.output}")


if __name__ == "__main__":
    main()
