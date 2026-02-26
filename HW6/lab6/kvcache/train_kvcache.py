"""
簡化版 KV cache 訓練腳本：
- 使用 ModernBERT encoder + 可緩存 decoder (model_kvcache.py)
- 同原資料 (TIFU/SAMSum)，批次 pad，標準 seq2seq CE loss
- 無 LoRA/FlyLoRA，專注增量推理支援
"""
import math
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from tqdm.auto import tqdm

# 讓腳本可在 kvcache 目錄下直接執行
ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT))
sys.path.append(str(ROOT.parent))

from model_kvcache import Seq2SeqWithCacheV2, build_masks
from data_utils_kvcache import build_dataloader

def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def causal_mask(tgt_len, device):
    mask = torch.triu(torch.ones(tgt_len, tgt_len, device=device), diagonal=1)
    mask = mask.masked_fill(mask == 1, float("-inf"))
    return mask


def run_epoch(dataloader: DataLoader, model: Seq2SeqWithCacheV2, device, optimizer, scheduler, pad_id, max_grad_norm=1.0, train=True):
    model.train(train)
    total_loss = 0.0
    steps = 0
    iterator = tqdm(dataloader, desc="train" if train else "eval", leave=False)
    if train and optimizer is not None:
        optimizer.zero_grad()
    for batch in iterator:
        src = batch["src"].to(device)
        tgt = batch["tgt"].to(device)
        src_len = batch["src_len"].to(device)
        tgt_len = batch["tgt_len"].to(device)
        # masks
        attn_mask, tgt_mask = build_masks(src, src_len, tgt)
        # shift
        dec_in = tgt[:, :-1]
        dec_tgt = tgt[:, 1:]
        logits = model(src, attn_mask, dec_in, tgt_mask=tgt_mask, memory_mask=None)
        loss = F.cross_entropy(logits.transpose(1, 2), dec_tgt, ignore_index=pad_id)
        if train and optimizer is not None:
            loss.backward()
            clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            optimizer.zero_grad()
        total_loss += loss.item()
        steps += 1
        iterator.set_postfix(loss=total_loss / max(1, steps))
    return total_loss / max(1, steps)


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 啟用 TF32 提升 float32 matmul 速度（若 GPU 支援）
    torch.set_float32_matmul_precision("high")
    model = Seq2SeqWithCacheV2().to(device)
    # dataloader
    base = ROOT.parent  # /HW6/lab6
    train_loader = build_dataloader(
        [str(base / "dataset/tifu/tifu_train.jsonl"), str(base / "dataset/samsun/train.csv")],
        tokenizer=model.tokenizer,
        batch_size=16,
        shuffle=True,
        num_workers=2,
        require_target=True,
    )
    val_loader = build_dataloader(
        [str(base / "dataset/tifu/tifu_val.jsonl"), str(base / "dataset/samsun/validation.csv")],
        tokenizer=model.tokenizer,
        batch_size=16,
        shuffle=False,
        num_workers=2,
        require_target=True,
    )
    pad_id = model.tokenizer.pad_token_id
    lr = 2e-4
    weight_decay = 0.01
    epochs = 20
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = math.ceil(len(train_loader))
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=min(200, steps_per_epoch * epochs // 10),
        num_training_steps=steps_per_epoch * epochs,
    )
    best_val = float("inf")
    for ep in range(1, epochs + 1):
        tr = run_epoch(train_loader, model, device, optimizer, scheduler, pad_id, train=True)
        with torch.no_grad():
            va = run_epoch(val_loader, model, device, optimizer=None, scheduler=None, pad_id=pad_id, train=False)
        print(f"epoch {ep} train {tr:.4f} | val {va:.4f}")
        if va < best_val:
            best_val = va
            Path("kvcache_checkpoints").mkdir(exist_ok=True)
            torch.save(model.state_dict(), "kvcache_checkpoints/best.pt")
            print("saved best.pt")

    # 簡單推理範例（增量解碼）
    sample = next(iter(val_loader))
    src = sample["src"][:1].to(device)
    attn_mask = torch.zeros_like(src, dtype=torch.long)
    l = sample["src_len"][0].item()
    attn_mask[:, :l] = 1
    gen = model.generate_with_cache(src, attn_mask, max_len=32)
    print("greedy output:", model.tokenizer.batch_decode(gen, skip_special_tokens=True))


if __name__ == "__main__":
    main()
