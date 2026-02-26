# %% [markdown]
# # 2025 DL Lab6: Text Summarization with Seq2Seq Model

# %% [markdown]
# Before we start, please put **your name** and **SID** in following format: <br>
# Hi I'm 陸仁賈, 314831000.

# %% [markdown]
# **Your Answer:**    
# Hi I'm XXX, XXXXXXXXXX.

# %% [markdown]
# ## Overview
# This assignment involves implementing a hybrid sequence-to-sequence model to perform text summarization on the SAMSum and Reddit TIFU datasets.
# 
# The model architecture is composed of two main parts:
# A pre-trained model utilized as the encoder.
# A new decoder which must be implemented from scratch.
# 
# The objective is to fine-tune the existing encoder while training the custom decoder from the beginning, enabling the complete model to generate accurate and concise summaries. Performance is measured using the standard summarization metric: ROUGE-L Score.

# %% [markdown]
# ## Kaggle Competition
# Kaggle is an online community of data scientists and machine learning practitioners. Kaggle allows users to find and publish datasets, explore and build models in a web-based data-science environment, work with other data scientists and machine learning engineers, and enter competitions to solve data science challenges.
# 
# This assignment use kaggle to calculate your grade.  
# Please use this [**LINK**](https://www.kaggle.com/t/efb569a4c0774de681e9f8426cfac364) to join the competition.

# %% [markdown]
# ## Unzip Data
# 
# Unzip dataset.zip
# 
# ### SAMSum
# + `train` : 14700
# + `val` : 818
# + `test` : 819
# 
# ### Redit_TIFU
# + `train` : 29498
# + `val` : 4212
# + `test` : 8429

# %%
import json
import shutil
from datetime import datetime
import csv
import math
import random
from pathlib import Path
from typing import Optional, Tuple, Union
from data_utils import *
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from transformers import get_linear_schedule_with_warmup
from torch.amp import autocast, GradScaler
from tqdm.auto import tqdm
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from transformer.Const import *
from transformer.Models import Seq2SeqModelWithFlashAttn
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

MODE = "train"  # set to "predict" for inference
CHECKPOINT_PATH = Path("checkpoints/latest.pt")
BEST_CHECKPOINT_PATH = Path("checkpoints/best.pt")
PREDICT_CHECKPOINT = Path("checkpoints/best.pt")
TIFU_TEST_PATH = Path("dataset/tifu/tifu_test.jsonl")
SAMSUN_TEST_PATH = Path("dataset/samsun/test.csv")
PREDICTION_OUTPUT = Path("result.csv")
PREDICTION_last_OUTPUT = Path("result_last.csv")
MAX_GENERATION_LEN = MAX_TARGET_LEN
TRAIN_EPOCHS = 30
TRAIN_BATCH_SIZE = 8
GRAD_ACCUM_STEPS = 2
GLOBAL_SEED = 42
NUM_WORKERS = 8
def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
BEST_ROUGE_CHECKPOINT_PATH = Path("checkpoints/best_rouge.pt")
ROUGE_EVERY = 2

DATASET_LOSS_WEIGHTS = {
    "tifu": 1.2,
    "samsum": 0.8,
    "unknown": 1.0,
}
END_TOKEN_RATIO = 0.3  # last 30% tokens
END_TOKEN_WEIGHT = 1.2
ROUGE_MAX_SAMPLES = None


# %%
def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# %%
import torch.nn as nn

model = Seq2SeqModelWithFlashAttn()
for name, mod in model.encoder.named_modules():
    if isinstance(mod, nn.Linear):
        print(name)

# %% [markdown]
# ## CREATE DATASET
# use ConCate dataset to handle multiple datasets situation

# %%
def build_dataset(
    path: List[Optional[str]],
    tokenizer: PreTrainedTokenizerBase,
    require_target: bool = True,
) -> Optional[Dataset]:
    if all(p is None for p in path):
        return None
    datasets = []
    for p in path:
        if p is not None:
            dataset = SquadSeq2SeqDataset(
                Path(p), tokenizer, max_source_len=MAX_SOURCE_LEN, max_target_len=MAX_TARGET_LEN, require_target=require_target
            )
            datasets.append(dataset)
    print(f"Built dataset with {sum(len(ds) for ds in datasets)} samples.")
    if len(datasets) == 1:
        return datasets[0]
    return ConcatDataset(datasets)

def build_dataloader(
    source: Union[Optional[Dataset], Optional[str]],
    batch_size: int = 4,
    shuffle: bool = False,
    num_workers: int = 8,
) -> Optional[DataLoader]:
    dataset = source
    collator = QACollator # Don't forget to define QACollator in data_utils.py
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collator,
        num_workers=num_workers,
        persistent_workers=True
    )


# %% [markdown]
# ## Main loop of your model

# %%
def _lcs_length(a_tokens, b_tokens):
    la, lb = len(a_tokens), len(b_tokens)
    dp = [0] * (lb + 1)
    for tok in a_tokens:
        prev = 0
        for j in range(lb):
            cur = dp[j + 1]
            if tok == b_tokens[j]:
                dp[j + 1] = prev + 1
            else:
                dp[j + 1] = max(dp[j + 1], dp[j])
            prev = cur
    return dp[-1]

def rouge_l_f1(prediction: str, reference: str) -> float:
    pred_tokens = prediction.split()
    ref_tokens = reference.split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    lcs = _lcs_length(pred_tokens, ref_tokens)
    recall = lcs / len(ref_tokens)
    precision = lcs / len(pred_tokens)
    if recall == 0 or precision == 0:
        return 0.0
    return 2 * recall * precision / (recall + precision)

def evaluate_rouge_l(model, dataloader, device, max_samples=None):
    model_was_training = model.training
    model.eval()
    scores = []
    processed = 0
    with torch.no_grad():
        iterator = tqdm(dataloader, desc="rouge_l", leave=False)
        for batch in iterator:
            input_ids = batch["src"].to(device)
            src_len = batch["src_len"].to(device=device, dtype=torch.int32)
            summaries = model.generate(
                input_ids=input_ids,
                src_seq_len=src_len,
                generation_limit=MAX_GENERATION_LEN,
                sampling=False,
            )
            tgt = batch["tgt"]
            tgt_lens = batch["tgt_len"].tolist()
            offset = 0
            refs = []
            for length in tgt_lens:
                ref_ids = tgt[offset : offset + length].tolist()
                offset += length
                refs.append(model.tokenizer.decode(ref_ids, skip_special_tokens=True))
            for pred, ref in zip(summaries, refs):
                scores.append(rouge_l_f1(pred, ref))
                processed += 1
                if max_samples is not None and processed >= max_samples:
                    break
            if max_samples is not None and processed >= max_samples:
                break
    if model_was_training:
        model.train()
    if not scores:
        return 0.0
    return sum(scores) / len(scores)



# %%
def run_epoch(
    dataloader: DataLoader,
    model: Seq2SeqModelWithFlashAttn,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler: Optional[object],
    pad_id: int,
    max_grad_norm: float,
    train: bool,
    accumulate_steps: int = 1,
    scaler: Optional[GradScaler] = None,
) -> float:
    model.train(train)
    total_loss = 0.0
    steps = 0
    iterator = tqdm(dataloader, desc="train" if train else "eval", leave=False)
    if train and optimizer is not None:
        optimizer.zero_grad()
    grad_step = max(1, accumulate_steps)
    autocast_enabled = device.type == "cuda"
    amp_dtype = getattr(model, "weight_dtype", torch.bfloat16)
    if amp_dtype not in (torch.float16, torch.bfloat16):
        amp_dtype = torch.float16
    dataset_weights = DATASET_LOSS_WEIGHTS
    for step_idx, batch in enumerate(iterator):
        src = batch["src"].to(device)
        tgt = batch["tgt"].to(device)
        src_seq_len = batch["src_len"].to(device=device, dtype=torch.int32)
        tgt_seq_len = batch["tgt_len"].to(device=device, dtype=torch.int32)
        dataset_labels = batch.get("dataset_label")
        if torch.any(tgt_seq_len < 2):
            raise ValueError("Each target sequence must contain at least BOS and EOS tokens.")
        offset = 0
        decoder_inputs = []
        decoder_targets = []
        decoder_seq_len_list = []
        for length in tgt_seq_len.tolist():
            seg = tgt[offset:offset + length]
            offset += length
            decoder_inputs.append(seg[:-1])
            decoder_targets.append(seg[1:])
            decoder_seq_len_list.append(length - 1)
        decoder_input_ids = torch.cat(decoder_inputs, dim=0)
        decoder_target_ids = torch.cat(decoder_targets, dim=0)
        decoder_seq_len = torch.tensor(decoder_seq_len_list, device=device, dtype=torch.int32)
        token_weights = None
        if dataset_labels is not None and decoder_seq_len_list:
            token_weights = torch.ones_like(decoder_target_ids, dtype=torch.float32, device=device)
            seq_offset = 0
            for label, seq_len in zip(dataset_labels, decoder_seq_len_list):
                if seq_len <= 0:
                    continue
                seq_slice = slice(seq_offset, seq_offset + seq_len)
                ds_weight = dataset_weights.get(label, dataset_weights.get("unknown", 1.0))
                if ds_weight != 1.0:
                    token_weights[seq_slice] *= ds_weight
                if END_TOKEN_RATIO > 0 and END_TOKEN_WEIGHT != 1.0:
                    tail_len = max(1, int(seq_len * END_TOKEN_RATIO))
                    tail_slice = slice(seq_offset + seq_len - tail_len, seq_offset + seq_len)
                    token_weights[tail_slice] *= END_TOKEN_WEIGHT
                seq_offset += seq_len
        with autocast(device_type='cuda', enabled=autocast_enabled, dtype=amp_dtype):
            logits = model(
                src_input_ids=src,
                trg_input_ids=decoder_input_ids,
                src_seq_len=src_seq_len,
                trg_seq_len=decoder_seq_len,
            )
            per_token_loss = F.cross_entropy(
                logits,
                decoder_target_ids,
                ignore_index=pad_id,
                label_smoothing=0.1 if train else 0.0,
                reduction='none',
            )
            if train and token_weights is not None:
                denom = torch.clamp(token_weights.sum(), min=1e-6)
                raw_loss = (per_token_loss * token_weights).sum() / denom
            else:
                raw_loss = per_token_loss.mean()
        if train and optimizer is not None:
            loss = raw_loss / grad_step
            do_step = ((step_idx + 1) % grad_step == 0) or ((step_idx + 1) == len(dataloader))
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            if do_step:
                if scaler is not None and scaler.is_enabled():
                    scaler.unscale_(optimizer)
                clip_grad_norm_(model.parameters(), max_grad_norm)
                if scaler is not None and scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                optimizer.zero_grad()
        total_loss += raw_loss.item()
        steps += 1
        iterator.set_postfix(loss=total_loss / max(1, steps))
    return total_loss / max(1, steps)


# %% [markdown]
# ## Checkpoints management

# %%
def load_checkpoint(
    model: Seq2SeqModelWithFlashAttn,
    path: Path,
    device: torch.device,
) -> None:
    state = torch.load(path, map_location=device)
    model.load_state_dict(state["model_state_dict"])

def save_checkpoint(
    model: Seq2SeqModelWithFlashAttn,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[object],
    path: Path,
    epoch: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    if scheduler is not None and hasattr(scheduler, "state_dict"):
        state["scheduler_state_dict"] = scheduler.state_dict()
    torch.save(state, path)


# %% [markdown]
# ## Training
# model = Seq2SeqModelWithFlashAttn(
#     transformer_model_path="answerdotai/ModernBERT-base",
#     freeze_encoder=True,
#     use_lora=True,
#     lora_r=16,
#     lora_target_modules=["Wqkv", "Wo", "Wi"],
#     unfreeze_last_n_layers=6,
# ).to(device)
# tokenizer = model.tokenizer
# checkpoint_path = CHECKPOINT_PATH
# best_checkpoint_path = BEST_CHECKPOINT_PATH
# 
# 
# 

# %%
### Hyperparameters and arguments ###
lr = 2e-4
weight_decay = 0.001
warmup_steps = 2000
epochs = TRAIN_EPOCHS
max_grad_norm = 1.0
batch_size = TRAIN_BATCH_SIZE
num_workers = NUM_WORKERS
#####################################
set_seed(GLOBAL_SEED)
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    raise RuntimeError("CUDA is required to run this code.")

# Check if flash attention is available
try:
    import flash_attn  # noqa: F401
except ImportError:
    raise ImportError("flash_attn is required to run this code.")

model = Seq2SeqModelWithFlashAttn(
    transformer_model_path="answerdotai/ModernBERT-base",
    freeze_encoder=True,
    use_lora=True,
    lora_r=24,
    lora_target_modules = [
        "attn.Wqkv",
        "attn.Wo",
        "mlp.Wi",
        "mlp.Wo",
    ],
    unfreeze_last_n_layers=6,
).to(device)
tokenizer = model.tokenizer
checkpoint_path = CHECKPOINT_PATH
best_checkpoint_path = BEST_CHECKPOINT_PATH


# %%
current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
run_dir = Path("runs") / f"run_{current_time}"
log_dir = run_dir / "logs"
run_ckpt_dir = run_dir / "checkpoints"
log_dir.mkdir(parents=True, exist_ok=True)
run_ckpt_dir.mkdir(parents=True, exist_ok=True)
log_file_path = log_dir / "training.log"
metrics_path = log_dir / "metrics.json"

def log_message(message: str, console: bool = True):
    if console:
        print(message)
    with log_file_path.open("a", encoding="utf-8") as fh:
        fh.write(message + "\n")

log_message(f"Starting run {run_dir}")
log_message(f"LoRA enabled: {getattr(model, 'use_lora', False)}")

train_set = build_dataset(
    ["dataset/tifu/tifu_train.jsonl", "dataset/samsun/train.csv"],
    tokenizer=model.tokenizer,
)
train_loader = build_dataloader(
    train_set,
    batch_size=batch_size,
    shuffle=True,
    num_workers=num_workers,
)
val_set = build_dataset(
    ["dataset/tifu/tifu_val.jsonl", "dataset/samsun/validation.csv"],
    tokenizer=model.tokenizer,
)
valid_loader = build_dataloader(
    val_set,
    batch_size=batch_size,
    shuffle=False,
    num_workers=num_workers,
)

enc_base_params, lora_params, dec_params = [], [], []
for name, param in model.named_parameters():
    if not param.requires_grad:
        continue
    if "lora_" in name:
        lora_params.append(param)
    elif name.startswith("encoder"):
        enc_base_params.append(param)
    else:
        dec_params.append(param)

param_groups = [
    {"params": enc_base_params, "lr": 5e-5, "weight_decay": weight_decay},
    {"params": lora_params, "lr": 5e-4, "weight_decay": 0.0},
    {"params": dec_params, "lr": 2e-4, "weight_decay": weight_decay},
]

optimizer = torch.optim.AdamW(param_groups)

'''
optimizer = torch.optim.AdamW(
    model.parameters(), lr=lr, weight_decay=weight_decay
)
'''
steps_per_epoch = math.ceil(len(train_loader) / GRAD_ACCUM_STEPS)
total_steps = epochs * steps_per_epoch

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=min(warmup_steps, total_steps),
    num_training_steps=total_steps,
)

amp_dtype = getattr(model, "weight_dtype", torch.bfloat16)
scaler = GradScaler(enabled=(device.type == "cuda" and amp_dtype == torch.float16))
best_val_ppl = float("inf")
best_val_rouge = float("-inf")
training_logs = []
for epoch in range(1, epochs + 1):
    train_loss = run_epoch(
        train_loader,
        model,
        device,
        optimizer,
        scheduler,
        tokenizer.pad_token_id,
        max_grad_norm,
        train=True,
        accumulate_steps=GRAD_ACCUM_STEPS,
        scaler=scaler,
    )
    msg = f"Epoch {epoch}/{epochs} - train loss: {train_loss:.4f}"
    with torch.no_grad():
        val_loss = run_epoch(
            valid_loader,
            model,
            device,
            optimizer=None,
            scheduler=None,
            pad_id=tokenizer.pad_token_id,
            max_grad_norm=max_grad_norm,
            train=False,
            accumulate_steps=1,
            scaler=None,
        )
    perplexity = math.exp(min(20, val_loss))
    msg += f" | val loss: {val_loss:.4f} | ppl: {perplexity:.2f}"

    rouge_score = None
    if ROUGE_EVERY > 0 and BEST_ROUGE_CHECKPOINT_PATH is not None and (epoch % ROUGE_EVERY == 0):
        rouge_score = evaluate_rouge_l(
            model,
            valid_loader,
            device,
            max_samples=None,
        )
        msg += f" | ROUGE-L: {rouge_score:.4f}"
        if rouge_score > best_val_rouge:
            best_val_rouge = rouge_score
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                path=BEST_ROUGE_CHECKPOINT_PATH,
                epoch=epoch,
            )
            shutil.copy2(BEST_ROUGE_CHECKPOINT_PATH, run_ckpt_dir / "best_rouge.pt")
    log_message(msg)
    training_logs.append({
        "epoch": epoch,
        "train_loss": float(train_loss),
        "val_loss": float(val_loss),
        "perplexity": float(perplexity),
    })
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(training_logs, fh, indent=2)
    if checkpoint_path is not None:
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            path=checkpoint_path,
            epoch=epoch,
        )
        shutil.copy2(checkpoint_path, run_ckpt_dir / "latest.pt")
    if (
        perplexity < best_val_ppl
        and best_checkpoint_path is not None
    ):
        log_message(f"saving best_perplexity_model at {epoch} epoch")
        print("saving best_perplexity")
        best_val_ppl = perplexity
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            path=best_checkpoint_path,
            epoch=epoch,
        )
        shutil.copy2(best_checkpoint_path, run_ckpt_dir / "best.pt")




# %% [markdown]
# ## Predict Result
# 
# Predict the labesl based on testing set. Upload to [Kaggle](https://www.kaggle.com/t/efb569a4c0774de681e9f8426cfac364).
# 
# **How to upload**
# 
# 1. To kaggle. Click "Submit Predictions"
# 2. Upload the result.csv
# 3. System will automaticlaly calculate the accuracy of 50% dataset and publish this result to leaderboard.

# %%
load_checkpoint(model, PREDICT_CHECKPOINT, device)
model.eval()
test_set = build_dataset(
    [TIFU_TEST_PATH, SAMSUN_TEST_PATH],
    tokenizer=model.tokenizer,
    require_target=False,
)
test_loader = build_dataloader(
    test_set,
    batch_size=batch_size,
    shuffle=False,
    num_workers=num_workers,
)
predictions: List[Tuple[str, str]] = []
with torch.no_grad():
    for sample in tqdm(test_loader, desc="predict", leave=False):
        input_ids = sample["src"].to(device)
        src_lens = sample["src_len"].to(device=device, dtype=torch.int32)
        ids = sample["id"] #list of ids
        summaries = model.generate(
            input_ids=input_ids,
            src_seq_len=src_lens,
            generation_limit=MAX_GENERATION_LEN,
            sampling=False,
            top_k=50,
            top_p=0.9,
        )
        predictions.extend(zip(ids, summaries))
output_path = PREDICTION_OUTPUT
write_predictions_csv(output_path, predictions)
print(f"Wrote {len(predictions)} predictions to {output_path}")

# %%
PREDICT_CHECKPOINT = Path("checkpoints/best_rouge.pt")
PREDICTION_OUTPUT = Path("result_best_rouge.csv")

load_checkpoint(model, PREDICT_CHECKPOINT, device)
model.eval()
test_set = build_dataset(
    [TIFU_TEST_PATH, SAMSUN_TEST_PATH],
    tokenizer=model.tokenizer,
    require_target=False,
)
test_loader = build_dataloader(
    test_set,
    batch_size=batch_size,
    shuffle=False,
    num_workers=num_workers,
)
predictions: List[Tuple[str, str]] = []
with torch.no_grad():
    for sample in tqdm(test_loader, desc="predict", leave=False):
        input_ids = sample["src"].to(device)
        src_lens = sample["src_len"].to(device=device, dtype=torch.int32)
        ids = sample["id"] #list of ids
        summaries = model.generate(
            input_ids=input_ids,
            src_seq_len=src_lens,
            generation_limit=MAX_GENERATION_LEN,
            sampling=False,
            top_k=50,
            top_p=0.9,
        )
        predictions.extend(zip(ids, summaries))
output_path = PREDICTION_OUTPUT
write_predictions_csv(output_path, predictions)
print(f"Wrote {len(predictions)} predictions to {output_path}")

# %% [markdown]
# ## FlyLoRA dual adapters (frozen base + two domains)
# 
# 這一段示範：載入既有 `best_rouge.pt`、凍結原模型與舊 LoRA，在 encoder 疊兩套 FlyLoRA（TIFU、Samsung），分別訓練後合併。

# %%
from flylora import (
    apply_flylora_adapters,
    freeze_except_flylora,
    set_flylora_trainable,
    activate_flylora,
    flylora_state_dict,
)

# FlyLoRA hyper-params
FLY_TARGET_MODULES = ["attn.Wqkv", "attn.Wo", "mlp.Wi", "mlp.Wo"]
FLY_RANK = 32
FLY_TOP_K = 8  # 關掉 top-k，先全用完整 rank
FLY_SPARSITY = 8 / 32  
FLY_ALPHA = FLY_RANK
FLY_ADAPTERS = ["tifu", "samsung"]
FLY_BASE_CKPT = Path("checkpoints/best_rouge.pt")

# 重新建一個模型專門給 FlyLoRA 疊加
fly_model = Seq2SeqModelWithFlashAttn(
    transformer_model_path="answerdotai/ModernBERT-base",
    freeze_encoder=True,
    use_lora=True,
    lora_r=24,
    lora_target_modules=FLY_TARGET_MODULES,
    unfreeze_last_n_layers=6,
).to(device)
load_checkpoint(fly_model, FLY_BASE_CKPT, device)
freeze_except_flylora(fly_model)

enc_replaced = apply_flylora_adapters(
    fly_model.encoder,
    target_module_substrings=FLY_TARGET_MODULES,
    rank=FLY_RANK,
    top_k=FLY_TOP_K,
    sparsity=FLY_SPARSITY,
    n_adapters=len(FLY_ADAPTERS),
    alpha=FLY_ALPHA,
    seed=GLOBAL_SEED,
)
# decoder 也套 FlyLoRA（自注意 / 交互注意 / FFN）
'''
DEC_TARGET_MODULES = ["w_qkv", "w_o", "w_q", "w_kv", "w_1", "w_2"]
dec_replaced = apply_flylora_adapters(
    fly_model.decoder,
    target_module_substrings=DEC_TARGET_MODULES,
    rank=FLY_RANK,
    top_k=FLY_TOP_K,
    sparsity=FLY_SPARSITY,
    n_adapters=len(FLY_ADAPTERS),
    alpha=FLY_ALPHA,
    seed=GLOBAL_SEED,
)
'''
print(f"FlyLoRA wrapped encoder modules (excluding peft lora_*): {enc_replaced}")
#print(f"FlyLoRA wrapped decoder modules: {dec_replaced}")
# 檢查 active adapters 初始設定
activate_flylora(fly_model, [0])
# 確認可訓參數數量 (encoder+decoder)
params = set_flylora_trainable(fly_model, adapter_idx=0)
print(f"Trainable flylora params for adapter0 (enc+dec): {sum(p.numel() for p in params)}")


# %%

# 準備各域的 dataloader
fly_train_loaders = {}
fly_valid_loaders = {}
for name, train_path, valid_path in [
    ("tifu", "dataset/tifu/tifu_train.jsonl", "dataset/tifu/tifu_val.jsonl"),
    ("samsung", "dataset/samsun/train.csv", "dataset/samsun/validation.csv"),
]:
    train_ds = build_dataset([train_path], tokenizer=fly_model.tokenizer)
    valid_ds = build_dataset([valid_path], tokenizer=fly_model.tokenizer)
    fly_train_loaders[name] = build_dataloader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    fly_valid_loaders[name] = build_dataloader(
        valid_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )


# %%

def train_flylora_adapter(domain: str, adapter_idx: int, epochs: int = 2, lr: float = 5e-4):
    
    activate_flylora(fly_model, [adapter_idx])
    
    params = set_flylora_trainable(fly_model, adapter_idx)
    print(f"[{domain}] Training {sum(p.numel() for p in params)} parameters with LR={lr}")
    
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    best_val = float("inf")
    for ep in range(1, epochs + 1):
        train_loss = run_epoch(
            fly_train_loaders[domain],
            fly_model,
            device,
            optimizer,
            scheduler=None,
            pad_id=fly_model.tokenizer.pad_token_id,
            max_grad_norm=max_grad_norm,
            train=True,
            accumulate_steps=GRAD_ACCUM_STEPS,
            scaler=None,
        )
        val_loss = run_epoch(
            fly_valid_loaders[domain],
            fly_model,
            device,
            optimizer=None,
            scheduler=None,
            pad_id=fly_model.tokenizer.pad_token_id,
            max_grad_norm=max_grad_norm,
            train=False,
            accumulate_steps=1,
            scaler=None,
        )
        print(f"[{domain}] epoch {ep}: train {train_loss:.4f} | val {val_loss:.4f}")
        best_val = min(best_val, val_loss)
    return best_val

# 依序訓練 TIFU (adapter 0) 與 Samsung (adapter 1)
train_flylora_adapter("tifu", adapter_idx=0, epochs=3, lr=2.5e-5)
train_flylora_adapter("samsung", adapter_idx=1, epochs=3, lr=2.5e-4)

# 儲存僅 FlyLoRA 參數（小檔案），避免覆蓋 base 模型
fly_state_path = Path("checkpoints/flylora_dual.pt")
torch.save(flylora_state_dict(fly_model), fly_state_path)
print(f"saved FlyLoRA adapters to {fly_state_path}")


# %%

## 合併推理：同時啟用兩個 FlyLoRA（TIFU + Samsung）
activate_flylora(fly_model, [0, 1])
fly_model.load_state_dict(torch.load(fly_state_path, map_location=device), strict=False)
fly_model.eval()

# 使用和之前相同的測試集合
fly_test_set = build_dataset(
    [TIFU_TEST_PATH, SAMSUN_TEST_PATH],
    tokenizer=fly_model.tokenizer,
    require_target=False,
)
fly_test_loader = build_dataloader(
    fly_test_set,
    batch_size=batch_size,
    shuffle=False,
    num_workers=num_workers,
)

fly_predictions: List[Tuple[str, str]] = []
with torch.no_grad():
    for sample in tqdm(fly_test_loader, desc="predict (FlyLoRA)"):
        input_ids = sample["src"].to(device)
        src_lens = sample["src_len"].to(device=device, dtype=torch.int32)
        ids = sample["id"]
        summaries = fly_model.generate(
            input_ids=input_ids,
            src_seq_len=src_lens,
            generation_limit=MAX_GENERATION_LEN,
            sampling=False,
            top_k=50,
            top_p=0.9,
        )
        fly_predictions.extend(zip(ids, summaries))

fly_output_path = Path("result_flylora_merge.csv")
with fly_output_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["id", "summary"])
    writer.writerows(fly_predictions)
print(f"FlyLoRA merged predictions saved to {fly_output_path}")



