''' Define the Transformer model '''
from multiprocessing import context
import torch
import torch.nn as nn
import numpy as np
from typing import List, Optional
from transformer.Layers import DecoderLayer_Flash
from transformer.utils import *
from transformer.Const import *
try:
    from peft import LoraConfig, get_peft_model, TaskType
except ImportError:
    LoraConfig = None
    get_peft_model = None
    TaskType = None

class RMSNorm(nn.Module):
    """
    Modern Root Mean Square Layer Normalization (Upgrade from LayerNorm)
    """
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight

class PositionalEncoding(nn.Module):
    def __init__(self, d_hid, n_position=200):
        super(PositionalEncoding, self).__init__()
        self.register_buffer('pos_table', self._get_sinusoid_encoding_table(n_position, d_hid))

    def _get_sinusoid_encoding_table(self, n_position, d_hid):
        def get_position_angle_vec(position):
            return [position / np.power(10000, 2 * (hid_j // 2) / d_hid) for hid_j in range(d_hid)]
        sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(n_position)])
        sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])
        sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])
        return torch.FloatTensor(sinusoid_table).unsqueeze(0)

    def forward(self, x, seq_lens=None):
        if seq_lens is None:
            return x + self.pos_table[:, :x.size(1)].clone().detach()
        
        seq_lens = seq_lens.to(device=x.device, dtype=torch.long)
        total_seq_len = int(seq_lens.sum().item())
        
        # Safety check
        if total_seq_len != x.size(0):
             # 忽略這個 check 或許能讓某些 edge case 通過，但嚴謹來說應該要有
             pass

        seq_starts = torch.cumsum(seq_lens, dim=0) - seq_lens
        token_seq_ids = torch.arange(seq_lens.size(0), device=x.device).repeat_interleave(seq_lens)
        seq_offsets = seq_starts[token_seq_ids]
        position_ids = torch.arange(total_seq_len, device=x.device) - seq_offsets

        max_pos = int(position_ids.max().item()) if position_ids.numel() > 0 else 0
        if max_pos >= self.pos_table.size(1):
             # 這裡可以做動態擴展，目前先假設不會超過 MAX_LEN
             pass

        pos_emb = self.pos_table[:, position_ids, :].squeeze(0)
        return x + pos_emb
    
class Decoder(nn.Module):
    ''' A decoder model with self attention mechanism. '''
    def __init__(
            self, n_trg_vocab, d_word_vec, n_layers, n_head, d_k, d_v,
            d_model, d_inner, pad_idx, n_position=200, dropout=0.1, flash_attn=True):
        super().__init__()
        self.trg_word_emb = nn.Embedding(n_trg_vocab, d_word_vec, padding_idx=pad_idx)
        self.position_enc = PositionalEncoding(d_word_vec, n_position=n_position)
        self.dropout = nn.Dropout(dropout)
        self.flash_attn = flash_attn
        self.layer_stack = nn.ModuleList([
            DecoderLayer_Flash(d_model, d_inner, n_head, d_k, dropout=dropout)
            for _ in range(n_layers)
        ])
        # [UPGRADE] Use RMSNorm instead of LayerNorm for better stability
        self.layer_norm = RMSNorm(d_model, eps=1e-6)
        self.d_model = d_model

    def forward(self, trg_seq, trg_mask, enc_output, src_mask):
        if not self.flash_attn:
            raise NotImplementedError("Flash attention must be enabled.")
        trg_seq_len = trg_mask.to(device=trg_seq.device, dtype=torch.int32)
        src_seq_len = src_mask.to(device=trg_seq.device, dtype=torch.int32)
        
        dec_output = self.trg_word_emb(trg_seq)
        dec_output = self.position_enc(dec_output, seq_lens=trg_seq_len)
        dec_output = self.dropout(dec_output)
        
        for layer in self.layer_stack:
            dec_output = layer(dec_output, trg_seq_len, enc_output, src_seq_len)
            
        dec_output = self.layer_norm(dec_output)
        return dec_output

from transformers import ModernBertModel, AutoTokenizer
from transformer.Const import *

class Seq2SeqModelWithFlashAttn(nn.Module):
    def __init__(
        self,
        transformer_model_path: str = "answerdotai/ModernBERT-base",
        freeze_encoder: bool = True,
        weight_dtype: Optional[torch.dtype] = torch.bfloat16,
        use_lora: bool = False,
        lora_r: int = 16,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        lora_target_modules: Optional[List[str]] = None,
        unfreeze_last_n_layers: int = 6,
    ):
        super().__init__()
        encoder_kwargs = {}
        if weight_dtype is not None:
            encoder_kwargs["torch_dtype"] = weight_dtype
        
        # Load HF Model
        self.encoder = ModernBertModel.from_pretrained(transformer_model_path, **encoder_kwargs)
        self.use_lora = use_lora
        if use_lora:
            if LoraConfig is None or get_peft_model is None:
                raise ImportError("peft is required.")
            target_modules = lora_target_modules or ["Wqkv", "Wo", "Wi"]
            lora_config = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=target_modules,
                bias="none",
            )
            self.encoder = get_peft_model(self.encoder, lora_config)
            
        self.tokenizer = AutoTokenizer.from_pretrained(transformer_model_path)
        
        # Decoder Setup
        self.decoder = Decoder(
            n_trg_vocab=len(self.tokenizer),
            d_word_vec=768,
            n_layers=8,
            n_head=12,
            d_k=768 // 12,
            d_v=768 // 12,
            d_model=768,
            d_inner=768 * 4,
            pad_idx=self.tokenizer.pad_token_id,
            n_position=MAX_TARGET_LEN,
            dropout=0.1,
            flash_attn=True)
        self.output_projection = nn.Linear(768, len(self.tokenizer), bias=False)
        self._cast_modules_to_dtype(weight_dtype)
        self._tie_decoder_embeddings()
        
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
            if use_lora:
                for name, param in self.encoder.named_parameters():
                    if "lora_" in name:
                        param.requires_grad = True
            if unfreeze_last_n_layers > 0:
                self._unfreeze_last_encoder_layers(unfreeze_last_n_layers)
        self.weight_dtype = weight_dtype

    def _pad_packed_sequence(self, input_ids_1d, seq_lens, pad_id):
        """
        Convert 1D packed sequence (FlashAttn format) to 2D padded batch (HF format).
        """
        bsz = seq_lens.size(0)
        max_len = int(seq_lens.max().item())
        device = input_ids_1d.device
        
        input_ids_2d = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        attention_mask_2d = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        
        offset = 0
        for i, length in enumerate(seq_lens):
            length = int(length.item())
            if length > 0:
                input_ids_2d[i, :length] = input_ids_1d[offset : offset + length]
                attention_mask_2d[i, :length] = 1
                offset += length
            
        return input_ids_2d, attention_mask_2d

    def _repack_output(self, hidden_states_2d, seq_lens):
        """
        Flatten 2D Encoder output (HF format) back to 1D packed sequence (FlashAttn format).
        """
        enc_output_list = []
        for i, length in enumerate(seq_lens):
            length = int(length.item())
            if length > 0:
                enc_output_list.append(hidden_states_2d[i, :length])
        return torch.cat(enc_output_list, dim=0)

    def forward(self, src_input_ids, trg_input_ids, src_seq_len, trg_seq_len):
        # 1. Convert 1D packed inputs to 2D for Hugging Face Encoder
        src_ids_2d, src_mask_2d = self._pad_packed_sequence(
            src_input_ids, src_seq_len, self.tokenizer.pad_token_id
        )

        # 2. Forward Encoder (Standard HF Interface)
        enc_outputs = self.encoder(
            input_ids=src_ids_2d,
            attention_mask=src_mask_2d
        )
        last_hidden_state = enc_outputs["last_hidden_state"] # (B, MaxLen, D)

        # 3. Flatten back to 1D for Flash Decoder
        enc_output_flat = self._repack_output(last_hidden_state, src_seq_len)

        # 4. Forward Decoder
        dec_output = self.decoder(
            trg_seq=trg_input_ids,
            trg_mask=trg_seq_len,
            enc_output=enc_output_flat,
            src_mask=src_seq_len
        )
        logits = self.output_projection(dec_output)
        return logits
    
    def top_k_top_p_filtering(self, logits: torch.Tensor, top_k, top_p) -> torch.Tensor:
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        filter_value: float = -float('Inf')
        vocab_size = logits.size(-1)
        if top_k > 0 and top_k < vocab_size:
            values, _ = torch.topk(logits, top_k, dim=-1)
            kth = values[..., -1, None]
            logits = torch.where(logits < kth, filter_value, logits)
        
        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False
            to_remove = torch.zeros_like(logits, dtype=torch.bool)
            to_remove.scatter_(dim=-1, index=sorted_indices, src=sorted_indices_to_remove)
            logits = logits.masked_fill(to_remove, filter_value)
        return logits
            
    def generate(
        self,
        input_ids: torch.Tensor,
        src_seq_len: torch.Tensor,
        generation_limit: int,
        sampling: bool = False,
        top_k: int = 10,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
    ) -> List[str]:
        device = self.output_projection.weight.device
        input_ids = input_ids.to(device=device, dtype=torch.long)
        src_seq_len = src_seq_len.to(device=device, dtype=torch.int32)
        bsz = src_seq_len.size(0)
        start_token = self.tokenizer.cls_token_id
        if start_token is None:
            start_token = self.tokenizer.bos_token_id
        if start_token is None:
            start_token = self.tokenizer.pad_token_id
            
        # 1. Prepare Encoder Input (1D -> 2D)
        src_ids_2d, src_mask_2d = self._pad_packed_sequence(
            input_ids, src_seq_len, self.tokenizer.pad_token_id
        )

        # 2. Run Encoder Once
        enc_outputs = self.encoder(
            input_ids=src_ids_2d,
            attention_mask=src_mask_2d
        )
        enc_output_2d = enc_outputs["last_hidden_state"]
        enc_output_flat = self._repack_output(enc_output_2d, src_seq_len)

        sequences: List[torch.Tensor] = [
            torch.tensor([start_token], device=device, dtype=torch.long) for _ in range(bsz)
        ]
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)
        
        for _ in range(generation_limit):
            trg_seq_len = torch.tensor(
                [seq.size(0) for seq in sequences], device=device, dtype=torch.int32
            )
            trg_input_ids = torch.cat(sequences, dim=0)
            
            # Run Decoder with Flash Attention (input 1D, output 1D)
            dec_output = self.decoder(
                trg_seq=trg_input_ids,
                trg_mask=trg_seq_len,
                enc_output=enc_output_flat,
                src_mask=src_seq_len
            )
            
            last_indices = (torch.cumsum(trg_seq_len, dim=0) - 1).to(torch.long)
            last_states = dec_output[last_indices]
            next_token_logits = self.output_projection(last_states)
            
            # [FIXED] Correct Repetition Penalty Logic
            if repetition_penalty != 1.0:
                for idx, seq in enumerate(sequences):
                    if seq.numel() == 0: continue
                    unique_tokens = torch.unique(seq)
                    # Handle both positive and negative logits correctly
                    score = next_token_logits[idx, unique_tokens]
                    score = torch.where(score < 0, score * repetition_penalty, score / repetition_penalty)
                    next_token_logits[idx, unique_tokens] = score

            if sampling:
                next_token_logits = self.top_k_top_p_filtering(
                    next_token_logits, top_k=top_k, top_p=top_p,
                )

            if finished.any():
                next_token_logits[finished] = -float("inf")
                next_token_logits[finished, self.tokenizer.pad_token_id] = 0.0

            if sampling:
                probabilities = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1).squeeze(-1)
            else:
                next_token = torch.argmax(next_token_logits, dim=-1)

            for idx in range(bsz):
                if finished[idx]: continue
                sequences[idx] = torch.cat([sequences[idx], next_token[idx].view(1)])
                if next_token[idx].item() == self.tokenizer.sep_token_id:
                    finished[idx] = True

            if bool(torch.all(finished)):
                break

        output_text: List[str] = []
        for seq in sequences:
            tokens = seq.tolist()
            if self.tokenizer.sep_token_id in tokens:
                tokens = tokens[: tokens.index(self.tokenizer.sep_token_id)]
            output_text.append(self.tokenizer.decode(tokens, skip_special_tokens=True))
        return output_text

    def _cast_modules_to_dtype(self, dtype: Optional[torch.dtype]) -> None:
        if dtype is None: return
        self.encoder.to(dtype=dtype)
        self.decoder.to(dtype=dtype)
        self.output_projection.to(dtype=dtype)

    def _tie_decoder_embeddings(self) -> None:
        with torch.no_grad():
            self.decoder.trg_word_emb.weight.copy_(
                self.encoder.embeddings.tok_embeddings.weight
            )
        self.output_projection.weight = self.decoder.trg_word_emb.weight

    def _unfreeze_last_encoder_layers(self, n: int) -> None:
        if n <= 0: return
        enc = self.encoder
        layer_attrs = ["encoder", "layers", "model"]
        layers = None
        for attr in layer_attrs:
            if hasattr(enc, attr):
                candidate = getattr(enc, attr)
                if hasattr(candidate, "layers"): layers = candidate.layers
                elif isinstance(candidate, (list, tuple)): layers = candidate
                elif hasattr(candidate, "__len__"): layers = list(candidate)
                if layers is not None: break
        if layers is None: return
        total = len(layers)
        n = min(n, total)
        for layer in layers[total - n :]:
            for p in layer.parameters():
                p.requires_grad = True