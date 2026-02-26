"""Generate summaries for Samsun validation CSV using a local Ollama model.

Input CSV columns: id, dialogue[, summary]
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


SYSTEM_PROMPT = "你是一名精簡且忠實的對話摘要助手，請用1-3句中文總結對話，不要捏造。"
USER_TEMPLATE = "對話：\n{dialogue}\n\n請生成摘要："


def read_csv(path: Path, max_samples: Optional[int] = None) -> Iterable[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for i, row in enumerate(reader):
            yield row
            if max_samples is not None and i + 1 >= max_samples:
                break


def write_csv(path: Path, rows: Iterable[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "summary"])
        writer.writerows([[row["id"], row["summary"]] for row in rows])


def generate_summary(model: str, dialogue: str, num_predict: Optional[int] = 128) -> str:
    prompt = USER_TEMPLATE.format(dialogue=dialogue.strip())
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
    text = resp.get("message", {}).get("content", "").strip()
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate summaries for Samsun validation CSV via Ollama.")
    parser.add_argument("--input", type=Path, default=Path("dataset/samsun/validation.csv"))
    parser.add_argument("--output", type=Path, default=Path("runs/ollama_samsun_val.csv"))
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
    for row in tqdm(read_csv(args.input, args.max_samples), desc="generating"):
        dialogue = row.get("dialogue", "")
        sid = row.get("id", "")
        summary = generate_summary(args.model, dialogue, num_predict=args.num_predict)
        outputs.append({"id": sid, "summary": summary})

    write_csv(args.output, outputs)
    print(f"Wrote {len(outputs)} rows to {args.output}")


if __name__ == "__main__":
    main()
