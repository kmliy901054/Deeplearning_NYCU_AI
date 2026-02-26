"""
KV-cache 版 Seq2Seq（V3）：
- Encoder: ModernBERT + PEFT LoRA (微調預訓練特徵)
- Decoder: FlyLoRA 架構 (從頭訓練的高效解碼器)
- 支援兩階段訓練：Base Training -> FlyLoRA Tuning
"""
import math
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ModernBertModel, AutoTokenizer
from peft import get_peft_model, LoraConfig, TaskType

# --- FlyLoRA Core Implementation ---

class FlyLoRALinear(nn.Module):
    """
    FlyLoRA Linear Layer
    - Base weight W0: 隨機初始化，Phase 1 訓練，Phase 2 凍結。
    - Matrix A: 固定、稀疏、隨機高斯投影。
    - Matrix B: 可訓練低秩矩陣。
    - Routing: 基於 Ax 的 Top-k 選擇。
    """
    def __init__(self, in_features, out_features, r=32, k=8, alpha=64, sparsity=0.25):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.k = k
        self.scaling = alpha / r

        # 1. Base Layer (W0) - Decoder 從頭訓練
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.zeros_(self.bias)

        # 2. FlyLoRA Components
        # Matrix A: Frozen, Sparse Random Projection
        self.register_buffer("lora_A", self._init_sparse_A(r, in_features, sparsity))
        
        # Matrix B: Trainable
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        
        # Load Balancing Bias
        self.lora_bias = nn.Parameter(torch.zeros(r))
        
        # 統計用
        self.register_buffer("activation_counts", torch.zeros(r))
        
        # 開關：控制是否使用 FlyLoRA 路徑
        self.enable_lora = False 

    def _init_sparse_A(self, r, n, sparsity):
        """初始化稀疏隨機矩陣 A ~ N(0, 1/r^2)"""
        # num_zeros = int(r * n * (1 - sparsity))
        weight = torch.randn(r, n) * (1 / r) 
        mask = torch.rand_like(weight) > (1 - sparsity)
        weight = weight * mask.float()
        return weight

    def forward(self, x):
        # Base forward
        base_out = F.linear(x, self.weight, self.bias)

        # 如果 FlyLoRA 被關閉 (Phase 1)，直接回傳 base_out
        if not self.enable_lora:
            return base_out

        # FlyLoRA path (Phase 2)
        # 1. Project: y = x A^T
        latent = F.linear(x, self.lora_A)
        
        # 2. Add Bias & Top-k Routing
        routing_logits = latent + self.lora_bias
        topk_vals, topk_inds = torch.topk(routing_logits.abs(), self.k, dim=-1)
        
        # 3. Create Mask
        mask = torch.zeros_like(routing_logits)
        mask.scatter_(-1, topk_inds, 1.0)
        
        # Update counts for load balancing analysis
        if self.training:
            with torch.no_grad():
                counts = mask.view(-1, self.r).sum(dim=0)
                self.activation_counts += counts

        # 4. Sparse Activation & Up-projection
        sparse_latent = latent * mask
        lora_out = F.linear(sparse_latent, self.lora_B)

        return base_out + (lora_out * self.scaling)

# --- Standard Modules ---

class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: int = 10000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x: torch.Tensor, seq_dim: int = -3, offset: int = 0):
        seq_len = x.shape[seq_dim]
        t = torch.arange(seq_len, device=x.device, dtype=self.inv_freq.dtype) + offset
        freqs = torch.einsum("l,d->ld", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb

def apply_rotary(q, k, rope_emb):
    sin, cos = rope_emb.sin()[None, :, None, :], rope_emb.cos()[None, :, None, :]
    q1 = (q * cos) + (rotate_half(q) * sin)
    k1 = (k * cos) + (rotate_half(k) * sin)
    return q1, k1

def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

class SelfAttnKV(nn.Module):
    def __init__(self, dim: int, n_head: int, dropout: float = 0.1, flylora_config=None):
        super().__init__()
        self.n_head = n_head
        self.d_head = dim // n_head
        LinearCls = FlyLoRALinear if flylora_config else nn.Linear
        kwargs = flylora_config if flylora_config else {}
        
        self.qkv = LinearCls(dim, dim * 3, **kwargs)
        self.o = LinearCls(dim, dim, **kwargs)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)
        self.rope = RotaryEmbedding(self.d_head)

    def forward(self, x, attn_mask=None, past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None):
        x_norm = self.norm(x)
        qkv = self.qkv(x_norm)
        q, k, v = qkv.chunk(3, dim=-1)
        B, T, _ = q.shape
        q = q.view(B, T, self.n_head, self.d_head)
        k = k.view(B, T, self.n_head, self.d_head)
        v = v.view(B, T, self.n_head, self.d_head)

        offset = 0
        if past_kv is not None:
            offset = past_kv[0].shape[1]

        rope_emb = self.rope(q, offset=offset)
        q, k = apply_rotary(q, k, rope_emb)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = k.permute(0, 2, 1, 3).reshape(B * self.n_head, T, self.d_head)
            v = v.permute(0, 2, 1, 3).reshape(B * self.n_head, T, self.d_head)
            k = torch.cat([past_k, k], dim=1)
            v = torch.cat([past_v, v], dim=1)
        else:
            k = k.permute(0, 2, 1, 3).reshape(B * self.n_head, T, self.d_head)
            v = v.permute(0, 2, 1, 3).reshape(B * self.n_head, T, self.d_head)

        q_ = q.permute(0, 2, 1, 3).reshape(B * self.n_head, T, self.d_head)
        current_k, current_v = k, v

        # Fix Mask Dtype
        if attn_mask is not None:
             if attn_mask.dtype != q_.dtype and attn_mask.is_floating_point():
                 attn_mask = attn_mask.to(q_.dtype)
             elif not attn_mask.is_floating_point() and attn_mask.dtype != torch.bool:
                 mask_float = torch.zeros_like(attn_mask, dtype=q_.dtype)
                 mask_float.masked_fill_(attn_mask == 0, torch.finfo(q_.dtype).min)
                 attn_mask = mask_float

        out = F.scaled_dot_product_attention(
            q_, k, v, 
            attn_mask=attn_mask, 
            dropout_p=self.drop.p if self.training else 0.0, 
            is_causal=False
        )
        
        out = out.reshape(B, self.n_head, -1, self.d_head).permute(0, 2, 1, 3).reshape(B, -1, self.n_head * self.d_head)
        out = self.o(out)
        out = self.drop(out)
        out = out + x
        return out, (current_k, current_v)

class CrossAttnKV(nn.Module):
    def __init__(self, dim: int, n_head: int, dropout: float = 0.1, flylora_config=None):
        super().__init__()
        self.n_head = n_head
        self.d_head = dim // n_head
        LinearCls = FlyLoRALinear if flylora_config else nn.Linear
        kwargs = flylora_config if flylora_config else {}

        self.q = LinearCls(dim, dim, **kwargs)
        self.kv = LinearCls(dim, dim * 2, **kwargs)
        self.o = LinearCls(dim, dim, **kwargs)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, memory, attn_mask=None, past_kv=None):
        x_norm = self.norm(x)
        q = self.q(x_norm)
        B, Tq, _ = q.shape
        
        if past_kv is not None:
            k, v = past_kv
        else:
            kv = self.kv(memory)
            k, v = kv.chunk(2, dim=-1)
            _, Tk, _ = k.shape
            k = k.view(B, Tk, self.n_head, self.d_head).permute(0, 2, 1, 3).reshape(B * self.n_head, Tk, self.d_head)
            v = v.view(B, Tk, self.n_head, self.d_head).permute(0, 2, 1, 3).reshape(B * self.n_head, Tk, self.d_head)
        
        q = q.view(B, Tq, self.n_head, self.d_head).permute(0, 2, 1, 3).reshape(B * self.n_head, Tq, self.d_head)
        
        # Fix Mask Dtype
        if attn_mask is not None:
            if attn_mask.dtype in [torch.long, torch.int, torch.int32, torch.int64]:
                mask_float = torch.zeros_like(attn_mask, dtype=q.dtype)
                mask_float.masked_fill_(attn_mask == 0, torch.finfo(q.dtype).min)
                attn_mask = mask_float
            elif attn_mask.dtype != q.dtype:
                attn_mask = attn_mask.to(q.dtype)

            if attn_mask.dim() == 2:
                mask_expanded = attn_mask.unsqueeze(1).unsqueeze(1)
                mask_expanded = mask_expanded.expand(B, self.n_head, Tq, -1)
                attn_mask = mask_expanded.reshape(B * self.n_head, Tq, -1)

        out = F.scaled_dot_product_attention(
            q, k, v, 
            attn_mask=attn_mask, 
            dropout_p=self.drop.p if self.training else 0.0, 
            is_causal=False
        )
        
        out = out.reshape(B, self.n_head, Tq, self.d_head).permute(0, 2, 1, 3).reshape(B, Tq, self.n_head * self.d_head)
        out = self.o(out)
        out = self.drop(out)
        out = out + x
        return out, (k, v)

class DecoderLayerCache(nn.Module):
    def __init__(self, dim=768, n_head=12, dim_ff=3072, dropout=0.1, flylora_config=None):
        super().__init__()
        self.self_attn = SelfAttnKV(dim, n_head, dropout, flylora_config)
        self.cross_attn = CrossAttnKV(dim, n_head, dropout, flylora_config)
        self.ff_norm = nn.LayerNorm(dim)
        
        LinearCls = FlyLoRALinear if flylora_config else nn.Linear
        kwargs = flylora_config if flylora_config else {}
        
        self.ff = nn.Sequential(
            LinearCls(dim, dim_ff, **kwargs),
            nn.GELU(),
            nn.Dropout(dropout),
            LinearCls(dim_ff, dim, **kwargs),
            nn.Dropout(dropout),
        )

    def forward(self, x, self_mask, memory, memory_mask, past_kv=None):
        self_kv, cross_kv = (None, None)
        if past_kv is not None:
            self_kv, cross_kv = past_kv
        x, new_self = self.self_attn(x, attn_mask=self_mask, past_kv=self_kv)
        x, new_cross = self.cross_attn(x, memory, attn_mask=memory_mask, past_kv=cross_kv)
        ff_out = self.ff(self.ff_norm(x))
        x = x + ff_out
        return x, (new_self, new_cross)

class DecoderWithCache(nn.Module):
    def __init__(self, vocab_size: int, dim=768, n_head=12, n_layers=2, dim_ff=3072, dropout=0.3, pad_id=0, flylora_config=None):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim, padding_idx=pad_id)
        self.layers = nn.ModuleList([
            DecoderLayerCache(dim, n_head, dim_ff, dropout, flylora_config) 
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(dim)

    def forward(self, tgt_ids, memory, tgt_mask=None, memory_mask=None, past_kvs=None):
        x = self.embed(tgt_ids)
        next_kvs = []
        for i, layer in enumerate(self.layers):
            past = past_kvs[i] if past_kvs is not None else None
            x, kv = layer(x, tgt_mask, memory, memory_mask, past_kv=past)
            next_kvs.append(kv)
        x = self.norm(x)
        return x, next_kvs

# --- Main Seq2Seq Model ---

class Seq2SeqWithCacheV2(nn.Module):
    def __init__(self, model_name="answerdotai/ModernBERT-base", n_layers=4, n_head=12, dim=768, dim_ff=3072, dropout=0.3, 
                 use_flylora_decoder=True, 
                 use_lora_encoder=True):
        super().__init__()
        
        # 1. Setup Encoder (ModernBERT)
        self.encoder = ModernBertModel.from_pretrained(model_name, torch_dtype=torch.bfloat16)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # 2. Apply PEFT LoRA to Encoder
        if use_lora_encoder:
            print("Applying PEFT LoRA to Encoder...")
            peft_config = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION, 
                inference_mode=False, 
                r=16,           # Encoder Rank
                lora_alpha=32, 
                lora_dropout=0.1,
                target_modules=["Wqkv"] # 修正：ModernBERT 使用融合的 QKV 層
            )
            self.encoder = get_peft_model(self.encoder, peft_config)
            self.encoder.print_trainable_parameters()
        else:
            print("Freezing Encoder (No LoRA)...")
            for param in self.encoder.parameters():
                param.requires_grad = False

        # 3. Setup Decoder (FlyLoRA)
        vocab_size = len(self.tokenizer)
        pad_id = self.tokenizer.pad_token_id
        
        flylora_config = {"r": 32, "k": 8, "alpha": 64} if use_flylora_decoder else None
        
        self.decoder = DecoderWithCache(vocab_size, dim=dim, n_head=n_head, n_layers=n_layers, 
                                        dim_ff=dim_ff, dropout=dropout, pad_id=pad_id,
                                        flylora_config=flylora_config)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.pad_id = pad_id
        self.use_flylora_decoder = use_flylora_decoder
        
        #self.lm_head.weight = self.decoder.embed.weight
    def encode(self, src_ids, attention_mask):
        out = self.encoder(input_ids=src_ids, attention_mask=attention_mask)
        return out.last_hidden_state

    def forward(self, src_ids, attention_mask, tgt_ids, tgt_mask=None, memory_mask=None):
        with torch.autocast(device_type=src_ids.device.type, dtype=torch.bfloat16):
            memory = self.encode(src_ids, attention_mask)
            dec_out, _ = self.decoder(tgt_ids, memory, tgt_mask, memory_mask, past_kvs=None)
            logits = self.lm_head(dec_out)
        return logits
    
    def switch_training_phase(self, mode="base"):
        """
        Phase 1 (Base): 訓練 Decoder W0 + Encoder LoRA, 關閉 FlyLoRA B
        Phase 2 (FlyLoRA): 訓練 Decoder FlyLoRA B + Encoder LoRA, 凍結 Decoder W0
        """
        print(f"Switching Decoder training phase to: {mode.upper()}")
        
        if self.use_flylora_decoder:
            for module in self.decoder.modules():
                if isinstance(module, FlyLoRALinear):
                    if mode == "base":
                        # Base Training: Train W0, Freeze B
                        module.enable_lora = False
                        module.weight.requires_grad = True
                        module.bias.requires_grad = True
                        module.lora_B.requires_grad = False
                        module.lora_bias.requires_grad = False
                    elif mode == "flylora":
                        # FlyLoRA Tuning: Freeze W0, Train B
                        module.enable_lora = True
                        module.weight.requires_grad = False
                        module.bias.requires_grad = False
                        module.lora_B.requires_grad = True
                        module.lora_bias.requires_grad = True
        
        # LM Head 始終保持訓練
        for param in self.lm_head.parameters():
            param.requires_grad = True
            
        # 計算可訓練參數
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"Trainable params: {trainable} / {total} ({trainable/total:.2%})")

    @torch.no_grad()
    def generate_with_cache(self, src_ids, attention_mask, max_len=64, 
                            bos_token_id=None, eos_token_id=None,
                            repetition_penalty=1.2,  # 推薦設為 1.2 以減少跳針
                            do_sample=False,         # [關鍵] 設為 False 使用 Greedy Decoding
                            temperature=1.0,         # 僅在 do_sample=True 時有效
                            top_k=50                 # 僅在 do_sample=True 時有效
                           ):
        device = src_ids.device
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            memory = self.encode(src_ids, attention_mask)
        
        batch = src_ids.size(0)
        if bos_token_id is None: 
            bos_token_id = self.tokenizer.bos_token_id or self.tokenizer.cls_token_id
        if eos_token_id is None: 
            eos_token_id = self.tokenizer.eos_token_id or self.tokenizer.sep_token_id
        
        input_ids = torch.full((batch, 1), bos_token_id, device=device, dtype=torch.long)
        past_kvs = None
        finished = torch.zeros(batch, dtype=torch.bool, device=device)
        outputs: List[torch.Tensor] = []
        
        memory_mask = attention_mask
        
        # 用來記錄生成過的 token 以便進行 repetition penalty
        generated_tokens = torch.zeros((batch, 0), dtype=torch.long, device=device)

        for _ in range(max_len):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                dec_out, past_kvs = self.decoder(
                    input_ids, 
                    memory, 
                    tgt_mask=None, 
                    memory_mask=memory_mask, 
                    past_kvs=past_kvs
                )
                # logits: (B, 1, Vocab) -> (B, Vocab)
                logits = self.lm_head(dec_out[:, -1, :])

                # --- 1. Repetition Penalty (懲罰重複詞) ---
                if repetition_penalty != 1.0 and generated_tokens.size(1) > 0:
                    # 簡易實作：對所有已經出現過的詞扣分
                    # 建立一個 mask，標記每個 batch 中出現過的 token
                    score = torch.gather(logits, 1, generated_tokens)
                    
                    # 如果 logit > 0，除以 penalty (變小)
                    # 如果 logit < 0，乘上 penalty (變得更負)
                    score = torch.where(score < 0, score * repetition_penalty, score / repetition_penalty)
                    
                    logits.scatter_(1, generated_tokens, score)

                # --- 2. Decoding Strategy (取樣 vs 貪婪) ---
                if do_sample:
                    # [Sampling Mode] 有隨機性，適合創意寫作
                    if temperature != 1.0 and temperature > 0:
                        logits = logits / temperature
                    
                    # Top-k Filtering
                    if top_k > 0:
                        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                        logits[logits < v[:, [-1]]] = -float('Inf')
                    
                    probs = F.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                
                else:
                    # [Greedy Mode] 總是選機率最高的字 (最穩)
                    next_token = torch.argmax(logits, dim=-1, keepdim=True)

            outputs.append(next_token)
            input_ids = next_token
            
            # 更新已生成紀錄
            generated_tokens = torch.cat([generated_tokens, next_token], dim=1)
            
            finished |= (next_token.squeeze(-1) == eos_token_id)
            if torch.all(finished): 
                break
                
        return torch.cat(outputs, dim=1) if outputs else torch.empty(batch, 0, device=device, dtype=torch.long)

def build_masks(src, src_len, tgt=None):
    device = src.device
    B, S = src.shape
    attn_mask = torch.zeros((B, S), dtype=torch.long, device=device)
    for i, l in enumerate(src_len.tolist()):
        attn_mask[i, :l] = 1
    
    causal = None
    if tgt is None:
        return attn_mask, None
        
    T = tgt.size(1)
    causal = torch.triu(torch.ones((T, T), device=device), diagonal=1)
    causal = causal.masked_fill(causal == 1, float("-inf"))
    return attn_mask, causal