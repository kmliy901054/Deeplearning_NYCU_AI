"""Utility to score summaries with a local Ollama model (e.g. deepseek-r1:8b)
for coverage/faithfulness and write JSONL."""

import argparse
import csv
import json
import sys
import time
import os
from pathlib import Path
from typing import Dict, Iterable, Iterator, Optional
from tqdm import tqdm

# -----------------------------------------------------------
# 預設設定 OLLAMA_NUM_PARALLEL=3（仍可用 --parallel 覆寫）
# -----------------------------------------------------------
os.environ.setdefault("OLLAMA_NUM_PARALLEL", "3")

try:
    import ollama  # pip install ollama
except ImportError as exc:
    raise SystemExit(
        "Please install the Ollama Python client first: pip install ollama"
    ) from exc


PROMPT_TEMPLATE = """You are a strict summary grader. Think silently, but only output a single-line JSON, nothing else.

Please score the summary of the dialogue/article below:
- coverage: does the summary cover the main information? (1-5)
- faithfulness: is the summary faithful to the source without fabrication? (1-5)

The ONLY output should be one-line JSON in this exact shape (double quotes required):
{{"id": "{sample_id}", "coverage": <1-5>, "faithfulness": <1-5>}}

Dialogue/Article:
{dialogue}

Summary:
{summary}
"""


def read_jsonl_records(path: Path, max_samples: Optional[int] = None) -> Iterator[Dict[str, str]]:
    """從 JSONL 讀取樣本，用於 TIFU 等格式。"""
    with path.open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue
            if max_samples is not None and i + 1 >= max_samples:
                break


def extract_fields(record: Dict[str, str]) -> Dict[str, str]:
    """抽出 id/context/summary，容忍 TIFU 的欄位結構。"""
    rid = (
        str(record.get("id", ""))
        or str(record.get("url", ""))
        or str(record.get("permalink", ""))
    )
    ctx = record.get("dialogue", "")
    if not ctx:
        for key in ("selftext_without_tldr", "context", "article"):
            if isinstance(record.get(key), str):
                ctx = record[key]
                break
    if not ctx:
        inst = record.get("instance")
        if isinstance(inst, dict):
            for key in ("selftext_without_tldr", "context", "article", "dialogue"):
                if isinstance(inst.get(key), str):
                    ctx = inst[key]
                    break
            if not rid:
                rid = str(inst.get("id", "")) or str(inst.get("url", "")) or str(inst.get("permalink", ""))
    summ = record.get("summary", "") or record.get("tldr", "")
    if not rid:
        rid = f"sample_{int(time.time())}_{abs(hash(ctx)) % 10000}"
    return {"id": rid, "dialogue": ctx, "summary": summ}


def count_rows(path: Path) -> int:
    """計算 JSONL 行數（忽略空行）。"""
    with path.open("r", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def remove_think_blocks(text: str) -> str:
    """保險：移除 deepseek-r1 可能輸出的 <think> ... </think> 思考內容。"""
    while True:
        start = text.find("<think>")
        end = text.find("</think>")
        if start != -1 and end != -1 and end > start:
            text = text[:start] + text[end + len("</think>"):]
        else:
            break
    return text


def _extract_json(text: str) -> str:
    """從模型輸出的文字中抽出第一個可解析的 JSON 物件字串。"""
    text = text.strip()

    # 去掉 ```json / ``` 這種包裹
    if text.startswith("```"):
        lines = text.splitlines()
        lines = [ln for ln in lines if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()

    # 逐字元找出所有平衡的 { ... } 片段
    json_candidates = []
    start = None
    depth = 0
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                json_candidates.append(text[start : i + 1])
                start = None
    # 如果沒有找到，用原文嘗試
    if not json_candidates:
        json_candidates.append(text)

    # 返回第一個候選，實際解析在 score_one 進一步處理
    return json_candidates[0]

def _fallback_parse(text: str) -> Optional[Dict[str, int]]:
    """從非 JSON 回應中盡力抽 coverage/faithfulness 分數."""
    # 嘗試找 coverage/faithfulness 後的數字
    patterns = [
        r"coverage[^0-9]*([1-5])[^0-9]+faithfulness[^0-9]*([1-5])",
        r"涵蓋度[^0-9]*([1-5])[^0-9]+忠實度[^0-9]*([1-5])",
        r"faithfulness[^0-9]*([1-5])[^0-9]+coverage[^0-9]*([1-5])",
    ]
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE | re.DOTALL)
        if m:
            a, b = m.group(1), m.group(2)
            return {"coverage": int(a), "faithfulness": int(b)}
    # 如果只有兩個 1-5 數字也接受
    nums = re.findall(r"\b([1-5])\b", text)
    if len(nums) >= 2:
        return {"coverage": int(nums[0]), "faithfulness": int(nums[1])}
    return None


def score_one(
    model: str,
    record: Dict[str, str],
    num_predict: Optional[int] = 128,
    max_retries: int = 3,
    retry_delay: float = 2.0,
) -> Optional[Dict[str, object]]:
    """呼叫 Ollama 上的模型，對單一樣本計算 coverage / faithfulness。"""
    dialogue = record.get("dialogue", "")
    summary = record.get("summary", "")
    sample_id = record.get("id", f"row_{int(time.time())}")

    prompt = PROMPT_TEMPLATE.format(dialogue=dialogue, summary=summary, sample_id=sample_id)

    for attempt in range(max_retries):
        try:
            options = {
                "temperature": 0.0,
            }
            # 如果 CLI 有指定 num_predict，就加進 options 做長度限制
            if num_predict is not None:
                options["num_predict"] = num_predict

            resp = ollama.chat(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": "你是嚴謹的摘要品質評分員。只輸出最終 JSON，一行即可，不要解釋，不要使用 Markdown。",
                    },
                    {"role": "user", "content": prompt},
                ],
                options=options,
                stream=False,
                think=False,
            )

            text = resp.get("message", {}).get("content", "")
            if not text:
                raise ValueError(f"Empty response from model. Raw resp: {resp}")

            text = remove_think_blocks(text)
            text = _extract_json(text)

            # 嘗試解析 JSON；若失敗，嘗試掃描多個候選
            data = None
            try:
                data = json.loads(text)
            except Exception:
                # 如果有多個 {..} 片段，逐個嘗試
                candidates = []
                start = None
                depth = 0
                for i, ch in enumerate(text):
                    if ch == "{":
                        if depth == 0:
                            start = i
                        depth += 1
                    elif ch == "}" and depth > 0:
                        depth -= 1
                        if depth == 0 and start is not None:
                            candidates.append(text[start : i + 1])
                            start = None
                for cand in candidates:
                    try:
                        data = json.loads(cand)
                        break
                    except Exception:
                        continue
            if data is None:
                data = _fallback_parse(text)
            if data is None:
                raise ValueError(f"Could not parse JSON from: {text[:200]}")

            return {
                "id": sample_id,
                "coverage": int(data.get("coverage", 0)),
                "faithfulness": int(data.get("faithfulness", 0)),
            }

        except Exception as err:
            if attempt + 1 >= max_retries:
                sys.stderr.write(f"[error] id={sample_id} failed after retries: {err}\n")
                return None
            time.sleep(retry_delay * (attempt + 1))  # 退避重試

    return None


def write_jsonl(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    """把評分結果寫成 JSONL。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            if row is None:
                continue
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    
    parser = argparse.ArgumentParser(
        description="Score summaries with a local Ollama model (e.g. deepseek-r1:8b) for coverage/faithfulness."
    )
    parser.add_argument("--input", type=Path, required=True, help="Path to JSONL with context/summary")
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL path")
    parser.add_argument("--model", type=str, default="deepseek-r1:8b", help="Model name in Ollama")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit number of rows")
    parser.add_argument(
        "--num-predict",
        type=int,
        default=None,
        help="Max tokens to generate (e.g. 64). 若不指定，使用模型預設（可能較慢）。",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=3,
        help="Set OLLAMA_NUM_PARALLEL (僅在有多個 request 並行時才會有明顯效果)",
    )

    args = parser.parse_args()

    # 覆寫 OLLAMA_NUM_PARALLEL
    os.environ["OLLAMA_NUM_PARALLEL"] = str(args.parallel)

    total_rows = count_rows(args.input)
    effective_total = min(total_rows, args.max_samples) if args.max_samples else total_rows
    print(f"Total rows in file: {total_rows}, will score: {effective_total}")

    scored = []
    for rec in tqdm(
        read_jsonl_records(args.input, args.max_samples),
        desc="scoring",
        total=effective_total if effective_total > 0 else None,
    ):
        scored.append(score_one(args.model, extract_fields(rec), num_predict=args.num_predict))

    write_jsonl(args.output, scored)
    print(f"Wrote {len(scored)} scored rows to {args.output}")
    print(f"Used OLLAMA_NUM_PARALLEL={os.environ['OLLAMA_NUM_PARALLEL']}")


if __name__ == "__main__":
    main()
