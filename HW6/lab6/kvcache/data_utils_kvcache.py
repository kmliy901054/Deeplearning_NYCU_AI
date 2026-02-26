import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedTokenizerBase


class Seq2SeqDataset(Dataset):
    """
    簡化版資料集讀取（支援 json/jsonl/csv），沿用原始語料（TIFU/SAMSum）不換資料。
    """

    def __init__(
        self,
        path: Path,
        tokenizer: PreTrainedTokenizerBase,
        max_source_len: int = 2048,
        max_target_len: int = 64,
        require_target: bool = True,
    ) -> None:
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
        self.samples: List[Dict[str, str]] = []
        self.tokenizer = tokenizer
        self.max_source_len = max_source_len
        self.max_target_len = max_target_len
        self.require_target = require_target

        suffix = path.suffix.lower()
        if suffix == ".csv":
            ds = load_dataset("csv", data_files=str(path), split="train")
        elif suffix in {".json", ".jsonl"}:
            ds = load_dataset("json", data_files=str(path), split="train")
        else:
            raise ValueError(f"Unsupported dataset format: {path}")

        for rec in ds:
            context = self._extract_field(rec, ["context", "dialogue"], ["selftext_without_tldr", "context", "article"])
            summary = self._extract_field(rec, ["summary", "tldr"], ["summary", "tldr"])
            if not context or (self.require_target and not summary):
                continue
            identifier = self._extract_id(rec) or f"sample_{len(self.samples)}"
            self.samples.append({"context": context, "summary": summary, "id": identifier})
        if not self.samples:
            raise ValueError(f"No data found in {path}")

    @staticmethod
    def _normalize_text(value: Any) -> str:
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, list):
            for item in value:
                normalized = Seq2SeqDataset._normalize_text(item)
                if normalized:
                    return normalized
        if isinstance(value, dict):
            text = value.get("text")
            if isinstance(text, str):
                return text.strip()
        return ""

    def _extract_field(self, record: Dict[str, Any], primary: Sequence[str], fallback: Sequence[str]) -> str:
        for key in primary:
            normalized = self._normalize_text(record.get(key))
            if normalized:
                return normalized
        instance = record.get("instance")
        if isinstance(instance, dict):
            for key in fallback:
                normalized = self._normalize_text(instance.get(key))
                if normalized:
                    return normalized
        return ""

    @staticmethod
    def _extract_id(record: Dict[str, Any]) -> str:
        def _sanitize(value: Optional[str]) -> str:
            if isinstance(value, str):
                value = value.strip()
                if value:
                    return value
            return ""

        record_id = _sanitize(record.get("id"))
        if record_id:
            return record_id
        for key in ("url", "permalink"):
            v = _sanitize(record.get(key))
            if v:
                if key == "permalink" and v.startswith("/"):
                    return f"https://www.reddit.com{v}"
                return v
        instance = record.get("instance")
        if isinstance(instance, dict):
            inst_id = _sanitize(instance.get("id"))
            if inst_id:
                return inst_id
            for key in ("url", "permalink"):
                v = _sanitize(instance.get(key))
                if v:
                    if key == "permalink" and v.startswith("/"):
                        return f"https://www.reddit.com{v}"
                    return v
        return ""

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        example = self.samples[idx]
        source_tokens = self.tokenizer.encode(
            example["context"],
            add_special_tokens=True,
            truncation=True,
            max_length=self.max_source_len,
        )
        if self.require_target:
            target_tokens = self.tokenizer.encode(
                example["summary"],
                add_special_tokens=True,
                truncation=True,
                max_length=self.max_target_len,
            )
        else:
            target_tokens = None
        return {
            "id": example["id"],
            "input_ids": source_tokens,
            "labels": target_tokens,
        }


def collate_fn(batch: List[Dict[str, List[int]]], pad_id: int) -> Dict[str, torch.Tensor]:
    # pad to max length in batch (batch_first)
    input_ids, labels, ids = [], [], []
    src_len, tgt_len = [], []
    for item in batch:
        ids.append(item["id"])
        src = item["input_ids"]
        input_ids.append(src)
        src_len.append(len(src))
        tgt = item.get("labels") or []
        labels.append(tgt)
        tgt_len.append(len(tgt))
    max_src = max(src_len)
    max_tgt = max(tgt_len) if labels else 0
    src_tensor = torch.full((len(batch), max_src), pad_id, dtype=torch.long)
    tgt_tensor = torch.full((len(batch), max_tgt), pad_id, dtype=torch.long)
    for i, (s, t) in enumerate(zip(input_ids, labels)):
        src_tensor[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        if t:
            tgt_tensor[i, : len(t)] = torch.tensor(t, dtype=torch.long)
    return {
        "src": src_tensor,
        "tgt": tgt_tensor,
        "src_len": torch.tensor(src_len, dtype=torch.int32),
        "tgt_len": torch.tensor(tgt_len, dtype=torch.int32),
        "id": ids,
    }


def build_dataloader(paths: List[str], tokenizer: PreTrainedTokenizerBase, batch_size=4, shuffle=False, num_workers=4, require_target=True):
    datasets = []
    for p in paths:
        if p:
            datasets.append(Seq2SeqDataset(Path(p), tokenizer, require_target=require_target))
    if not datasets:
        return None
    if len(datasets) == 1:
        ds = datasets[0]
    else:
        from torch.utils.data import ConcatDataset

        ds = ConcatDataset(datasets)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id),
    )
