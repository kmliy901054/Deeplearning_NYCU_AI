"""
Use a local Ollama model to generate Samsung test summaries using few-shot style
from the validation set.

Input:
  - validation: CSV with id,dialogue,summary (style examples)
  - test: CSV with id,dialogue (no summary)
Output:
  - CSV with id,summary
"""

import argparse
import csv
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from tqdm import tqdm
import ollama  # pip install ollama


def read_csv(path: Path, max_samples: Optional[int] = None) -> Iterable[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for i, row in enumerate(reader):
            yield row
            if max_samples is not None and i + 1 >= max_samples:
                break


def write_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "summary"])
        for row in rows:
            writer.writerow([row["id"], row["summary"]])


def build_few_shot_prompt(shots: List[Dict[str, str]]) -> str:
    """
    Build few-shot examples in English:
    Dialogue:
    ...
    Summary:
    ...
    """
    blocks = []
    for s in shots:
        dia = s.get("dialogue", "").strip()
        summ = s.get("summary", "").strip()
        if not dia or not summ:
            continue
        blocks.append(f"Dialogue:\n{dia}\nSummary:\n{summ}")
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
    parser = argparse.ArgumentParser(description="Generate Samsung test summaries using few-shot style from validation.")
    parser.add_argument("--val", type=Path, default=Path("dataset/samsun/validation.csv"))
    parser.add_argument("--test", type=Path, default=Path("dataset/samsun/test.csv"))
    parser.add_argument("--output", type=Path, default=Path("runs/ollama_samsun_test.csv"))
    parser.add_argument("--model", type=str, default="deepseek-r1:8b", help="Ollama model name")
    parser.add_argument("--num-shots", type=int, default=8, help="Number of few-shot examples from validation")
    parser.add_argument("--num-predict", type=int, default=None, help="Max tokens (None = unlimited)")
    parser.add_argument("--parallel", type=int, default=3, help="Set OLLAMA_NUM_PARALLEL")
    args = parser.parse_args()

    # Allow parallel Ollama requests
    os.environ["OLLAMA_NUM_PARALLEL"] = str(args.parallel)

    # Load few-shot examples
    val_shots = list(read_csv(args.val, max_samples=args.num_shots))
    few_shot_block = build_few_shot_prompt(val_shots)

    # English system prompt
    system_prompt = (
        "You are a concise and faithful dialogue summarization assistant. "
        "Follow the tone and brevity of the provided examples. "
        "Do not invent any information not present in the dialogue."
    )

    outputs: List[Dict[str, str]] = []

    for row in tqdm(read_csv(args.test, None), desc="generating"):
        dialogue = row.get("dialogue", "")
        sid = row.get("id", "")

        # User prompt without producing "Summary:" in output
        user_prompt = f"{few_shot_block}\n\nDialogue:\n{dialogue}\nSummary:\n"

        summary = generate_summary(
            model=args.model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            num_predict=args.num_predict,
        )

        outputs.append({"id": sid, "summary": summary})

    write_csv(args.output, outputs)
    print(f"Wrote {len(outputs)} rows to {args.output}")


if __name__ == "__main__":
    main()
