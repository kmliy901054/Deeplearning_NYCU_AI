''' Define the sublayers in encoder/decoder layer '''
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch
from flash_attn import flash_attn_varlen_qkvpacked_func, flash_attn_varlen_func
from transformer.utils import seqlen2cu_len

# [UPGRADE 1] 加入 RMSNorm 類別
class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight

class MultiHeadSelfAttention_Flash(nn.Module):
    ''' Multi-Head self Attention module with Flash Attention '''

    def __init__(self, n_head, d_model, d_qkv, dropout=0.1, causal=False):
        super().__init__()
        self.n_head = n_head
        self.d_qkv = d_qkv
        self.w_qkv = nn.Linear(d_model, 3 * n_head * d_qkv, bias=False)
        self.w_o = nn.Linear(n_head * d_qkv, d_model, bias=False)
        self.dropout_rate = dropout
        self.dropout_layer = nn.Dropout(dropout)
        
        # [UPGRADE 2] 使用 RMSNorm
        self.layer_norm = RMSNorm(d_model, eps=1e-6)
        self.causal = causal

    def forward(self, x, seq_lens):
        # [UPGRADE 3] Pre-Norm 架構：先做 Norm，再做 Attention
        # 保存 Residual (未經 Norm 的原始輸入)
        residual = x
        x = self.layer_norm(x)

        seq_lens = seq_lens.to(device=x.device, dtype=torch.int32)
        qkv = self.w_qkv(x)
        qkv = qkv.view(-1, 3, self.n_head, self.d_qkv).contiguous()
        
        cu_seqlens = seqlen2cu_len(seq_lens)
        max_len = int(seq_lens.max().item())
        drop_rate = self.dropout_rate if self.training else 0.0
        
        output = flash_attn_varlen_qkvpacked_func(
            qkv, cu_seqlens, max_len, dropout_p=drop_rate, causal=self.causal
        )
        
        output = output.reshape(-1, self.n_head * self.d_qkv)
        output = self.w_o(output)
        output = self.dropout_layer(output)
        
        # [UPGRADE 3] Pre-Norm 架構：最後才加 Residual
        return residual + output

class MultiHeadCrossAttention_Flash(nn.Module):
    def __init__(self, n_head, d_model, d_qkv, dropout=0.1, causal=False):
        super().__init__()
        self.n_head = n_head
        self.d_qkv = d_qkv
        self.w_q = nn.Linear(d_model, n_head * d_qkv, bias=False)
        self.w_kv = nn.Linear(d_model, 2 * n_head * d_qkv, bias=False)
        self.w_o = nn.Linear(n_head * d_qkv, d_model, bias=False)
        self.dropout_layer = nn.Dropout(dropout)
        self.dropout_rate = dropout
        
        # [UPGRADE 2] 使用 RMSNorm
        self.layer_norm = RMSNorm(d_model, eps=1e-6)
        self.causal = causal

    def forward(self, x_q, x_kv, seq_lens_q, seq_lens_kv):
        # [UPGRADE 3] Pre-Norm 架構
        residual = x_q
        x_q = self.layer_norm(x_q) # 只 Norm Query 這一端

        drop_rate = self.dropout_rate if self.training else 0.0
        seq_lens_q = seq_lens_q.to(device=x_q.device, dtype=torch.int32)
        seq_lens_kv = seq_lens_kv.to(device=x_q.device, dtype=torch.int32)
        
        q = self.w_q(x_q).view(-1, self.n_head, self.d_qkv).contiguous()
        kv = self.w_kv(x_kv).view(-1, 2, self.n_head, self.d_qkv).contiguous()
        k, v = kv[:, 0], kv[:, 1]
        
        cu_seqlens_q = seqlen2cu_len(seq_lens_q)
        cu_seqlens_kv = seqlen2cu_len(seq_lens_kv)
        max_len_q = int(seq_lens_q.max().item())
        max_len_kv = int(seq_lens_kv.max().item())
        
        output = flash_attn_varlen_func(
            q, k, v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_kv,
            max_seqlen_q=max_len_q,
            max_seqlen_k=max_len_kv,
            dropout_p=drop_rate,
            causal=self.causal,
        )
        
        output = output.reshape(-1, self.n_head * self.d_qkv)
        output = self.w_o(output)
        output = self.dropout_layer(output)
        
        return residual + output # Residual Connection

class SwiGLUFFN(nn.Module):
    def __init__(self, d_in, d_hid, dropout=0.1):
        super().__init__()
        # SwiGLU 需要三個 Linear 層
        # w_gate: 控制閘門
        # w_in: 實際數值
        # w_out: 輸出投影
        
        # 注意：SwiGLU 的隱藏層通常建議設為 (2/3) * 4 * d_model，
        # 但為了方便，我們維持 d_hid (通常是 4*d_model) 或稍微縮小以節省參數
        self.w_gate = nn.Linear(d_in, d_hid, bias=False)
        self.w_in = nn.Linear(d_in, d_hid, bias=False)
        self.w_out = nn.Linear(d_hid, d_in, bias=False)
        
        self.layer_norm = RMSNorm(d_in, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        x = self.layer_norm(x) # Pre-Norm

        # SwiGLU Logic: (SiLU(Gate) * Value) -> Out
        # F.silu 就是 Swish 函數
        gate = F.silu(self.w_gate(x))
        value = self.w_in(x)
        x = gate * value
        
        x = self.w_out(x)
        x = self.dropout(x)
        
        return residual + x

class PositionwiseFeedForward(nn.Module):
    ''' A two-feed-forward-layer module '''

    def __init__(self, d_in, d_hid, dropout=0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_in, d_hid) 
        self.w_2 = nn.Linear(d_hid, d_in) 
        # [UPGRADE 2] 使用 RMSNorm
        self.layer_norm = RMSNorm(d_in, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # [UPGRADE 3] Pre-Norm 架構
        residual = x
        x = self.layer_norm(x)

        # [UPGRADE 4] 使用 SiLU (Swish) 替代 GELU
        x = self.w_2(F.silu(self.w_1(x)))
        x = self.dropout(x)
        
        return residual + x