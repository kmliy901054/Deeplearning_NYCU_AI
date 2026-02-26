"""
Use a local Ollama model to generate TIFU test summaries using few-shot style
from the validation set.

Input:
  - val JSONL: each line contains context/selftext/... and summary
  - test JSONL: each line contains context/selftext/... (no summary)
Output:
  - CSV with id, summary
"""

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from tqdm import tqdm
import ollama  # pip install ollama


def read_jsonl(path: Path, max_samples: Optional[int] = None) -> Iterable[Dict[str, object]]:
    with path.open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)
            if max_samples is not None and i + 1 >= max_samples:
                break


def write_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "summary"])
        for row in rows:
            writer.writerow([row["id"], row["summary"]])


def extract_context(record: Dict[str, object]) -> str:
    # Try top-level keys
    for key in ("selftext_without_tldr", "context", "article", "dialogue"):
        val = record.get(key)
        if isinstance(val, str):
            return val
    # Try nested "instance"
    instance = record.get("instance")
    if isinstance(instance, dict):
        for key in ("selftext_without_tldr", "context", "article", "dialogue"):
            val = instance.get(key)
            if isinstance(val, str):
                return val
    return ""


def extract_summary(record: Dict[str, object]) -> str:
    # Try top-level
    for key in ("summary", "tldr"):
        val = record.get(key)
        if isinstance(val, str):
            return val
    # Try nested "instance"
    instance = record.get("instance")
    if isinstance(instance, dict):
        for key in ("summary", "tldr"):
            val = instance.get(key)
            if isinstance(val, str):
                return val
    return ""


def extract_id(record: Dict[str, object], fallback_idx: int) -> str:
    # Try top-level id/url
    for key in ("id", "url"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    # Try nested "instance"
    instance = record.get("instance")
    if isinstance(instance, dict):
        for key in ("id", "url"):
            val = instance.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    # Fallback
    return f"sample_{fallback_idx}"


def build_few_shot_prompt(shots: List[Dict[str, object]]) -> str:
    """
    Build few-shot examples in English format:

    Article:
    ...
    Summary:
    ...
    """
    blocks = []
    for s in shots:
        ctx = extract_context(s).strip()
        summ = extract_summary(s).strip()
        if not ctx or not summ:
            continue
        blocks.append(f"Article:\n{ctx}\nSummary:\n{summ}")
    return "\n\n".join(blocks)


def generate_summary(model: str, system_prompt: str, user_prompt: str, num_predict: Optional[int]) -> str:
    options = {"temperature": 0.2}
    if num_predict is not None:
        options["num_predict"] = num_predict
    resp = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        options=options,
        stream=False,
        think=False,
    )
    return resp.get("message", {}).get("content", "").strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate TIFU test summaries with few-shot style from validation."
    )
    parser.add_argument("--val", type=Path, default=Path("dataset/tifu/tifu_val.jsonl"))
    parser.add_argument("--test", type=Path, default=Path("dataset/tifu/tifu_test.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("runs/ollama_tifu_test.csv"))
    parser.add_argument("--model", type=str, default="deepseek-r1:8b", help="Ollama model name")
    parser.add_argument("--num-shots", type=int, default=16, help="Few-shot examples from validation")
    parser.add_argument("--num-predict", type=int, default=None, help="Max tokens to generate (None=unlimited)")
    parser.add_argument("--parallel", type=int, default=3, help="Set OLLAMA_NUM_PARALLEL")
    args = parser.parse_args()

    # Allow parallel Ollama requests
    os.environ["OLLAMA_NUM_PARALLEL"] = str(args.parallel)

    # Load few-shot examples
    val_shots = list(read_jsonl(args.val, max_samples=args.num_shots))
    few_shot_block = build_few_shot_prompt(val_shots)

    # English system prompt
    system_prompt = (
        "You are a concise and faithful summarization assistant. "
        "Follow the tone, style, and brevity of the provided examples. "
        "Do not invent any information that is not present in the article."
    )

    outputs: List[Dict[str, str]] = []

    for idx, rec in enumerate(tqdm(read_jsonl(args.test, None), desc="generating")):
        ctx = extract_context(rec)
        rid = extract_id(rec, idx)

        # Prompt in English; do NOT ask the model to output the literal '摘要:'
        # We end with 'Summary:\\n' so the model directly continues with the summary text.
        user_prompt = f"{few_shot_block}\n\nArticle:\n{ctx}\nSummary:\n"

        summary = generate_summary(
            model=args.model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            num_predict=args.num_predict,
        )
        outputs.append({"id": rid, "summary": summary})

    write_csv(args.output, outputs)
    print(f"Wrote {len(outputs)} rows to {args.output}")


if __name__ == "__main__":
    main()
