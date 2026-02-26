import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Iterable, List, Sequence

def _make_sparse_random_A(
    n_adapters: int,
    rank: int,
    in_features: int,
    sparsity: float,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 42,
) -> torch.Tensor:
    """
    Create a fixed sparse random projection matrix for each adapter.
    Shape: (n_adapters, rank, in_features)
    """
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    
    # [CORRECTION Point 5] Sparsity Implementation
    # Paper Section 3.1 mentions "exactly p non-zero entries". 
    # Here we use Bernoulli sampling (approximate) for efficiency.
    mask = (torch.rand((n_adapters, rank, in_features), device=device, generator=gen) < sparsity).to(dtype)
    
    # [CORRECTION Point 2] Variance Scaling
    # Paper Appendix A.1: entries sampled from N(0, 1/r^2).
    # torch.randn gives N(0, 1). To convert to std=1/r, we divide by r.
    # (Previous code divided by sqrt(r) which was incorrect).
    A = torch.randn((n_adapters, rank, in_features), device=device, dtype=dtype, generator=gen) * mask / rank
    return A


class MultiFlyLoRALinear(nn.Module):
    """
    Wrap a linear layer with multiple FlyLoRA adapters.
    
    Implementation includes:
    1. Fixed Sparse Random A (Distance preserving)
    2. Zero-initialized Trainable B
    3. Top-k Selection with Load Balancing Bias
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int,
        top_k: int,
        sparsity: float = 0.25,
        n_adapters: int = 2,
        alpha: float = None,
        seed: int = 42,
    ):
        super().__init__()
        if not isinstance(base_linear, nn.Linear):
            raise TypeError("MultiFlyLoRALinear expects an nn.Linear as base.")

        self.base = base_linear
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.rank = rank
        self.top_k = top_k if top_k is not None else rank
        self.n_adapters = n_adapters
        self.alpha = alpha if alpha is not None else rank
        self.scaling = self.alpha / float(rank)

        # 1. Setup A (Fixed, Sparse) 
        A = _make_sparse_random_A(
            n_adapters=n_adapters,
            rank=rank,
            in_features=self.in_features,
            sparsity=sparsity,
            device=base_linear.weight.device,
            dtype=base_linear.weight.dtype,
            seed=seed,
        )
        self.register_buffer("flylora_A", A, persistent=True)

        # [CORRECTION Point 4] Load Balancing Bias (d)
        # Paper Eq 9: bias term added to Ax before Top-K selection.
        # Initialized to zeros.
        d = torch.zeros((n_adapters, rank), device=base_linear.weight.device, dtype=base_linear.weight.dtype)
        self.register_buffer("flylora_d", d, persistent=True)

        # 2. Setup B (Trainable)
        self.flylora_B = nn.ParameterList()
        for _ in range(n_adapters):
            B = torch.zeros((self.out_features, rank), device=base_linear.weight.device, dtype=base_linear.weight.dtype)
            
            # [CORRECTION Point 1] B Initialization
            # Since A is random, B must be zero-initialized so the adapter starts as Identity.
            # Using Kaiming init here would destroy pre-trained weights immediately.
            nn.init.zeros_(B) 
            self.flylora_B.append(nn.Parameter(B))

        # Default active adapter is index 0
        self.active_adapters: List[int] = [0]

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def set_active(self, adapters: Sequence[int]) -> None:
        self.active_adapters = list(adapters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Original model output
        base_out = self.base(x)
        
        orig_shape = x.shape
        x_flat = x.view(-1, self.in_features)

        delta = 0.0
        for idx in self.active_adapters:
            A = self.flylora_A[idx]  # Shape: (rank, in_features)
            d = self.flylora_d[idx]  # Shape: (rank,)
            
            # 1. Projection: y = Ax
            proj = F.linear(x_flat, A)  # Shape: (batch*, rank)
            
            # 2. Top-K Selection with Bias
            # Paper Eq 10 implies routing is based on argmax(Ax + d)
            routing_logits = proj + d
            
            if 0 < self.top_k < self.rank:
                # Select top-k indices based on magnitude of (Ax + d)
                # Note: Paper uses (Ax+d) for selection. 
                # The values passed to B are the original projections 'proj' masked by this selection.
                _, topk_idx = torch.topk(routing_logits.abs(), self.top_k, dim=-1)
                
                # Create mask
                mask = torch.zeros_like(proj)
                mask.scatter_(1, topk_idx, 1.0)
                
                # Apply mask
                # [CORRECTION Point 3] Extra Scaling Removed
                # Removed *(self.rank / self.top_k). The paper Eq 10 does not include inverted scaling.
                proj_masked = proj * mask 
            else:
                proj_masked = proj

            # 3. Up-Projection: z = B @ y_masked
            B = self.flylora_B[idx]
            delta += F.linear(proj_masked, B)  # Shape: (batch*, out_features)

        delta = delta.view(*orig_shape[:-1], self.out_features)
        
        # Final scaling by alpha/r
        return base_out + self.scaling * delta


def apply_flylora_adapters(
    model: nn.Module,
    target_module_substrings: Iterable[str],
    rank: int,
    top_k: int,
    sparsity: float,
    n_adapters: int = 2,
    alpha: float = None,
    seed: int = 42,
    exclude_substrings: Iterable[str] = ("lora_",),
) -> List[str]:
    """
    Recursively wrap target Linear modules with MultiFlyLoRALinear.
    Returns list of replaced module names.
    """
    replaced: List[str] = []

    def _wrap(module: nn.Module, prefix: str = ""):
        for name, child in list(module.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear) \
               and any(t in full_name for t in target_module_substrings) \
               and not any(ex in full_name for ex in exclude_substrings):
                
                # Create the FlyLoRA wrapper
                wrapped = MultiFlyLoRALinear(
                    base_linear=child,
                    rank=rank,
                    top_k=top_k,
                    sparsity=sparsity,
                    n_adapters=n_adapters,
                    alpha=alpha,
                    seed=seed,
                )
                setattr(module, name, wrapped)
                replaced.append(full_name)
            else:
                _wrap(child, full_name)

    _wrap(model)
    return replaced


def freeze_except_flylora(model: nn.Module) -> None:
    """Freeze all parameters; FlyLoRA B remain trainable (set later via set_flylora_trainable)."""
    for p in model.parameters():
        p.requires_grad = False


def set_flylora_trainable(model: nn.Module, adapter_idx: int) -> List[nn.Parameter]:
    """
    Enable gradients only for the chosen adapter's Matrix B; return param list.
    """
    trainable: List[nn.Parameter] = []
    for module in model.modules():
        if isinstance(module, MultiFlyLoRALinear):
            # Ensure the forward pass uses this adapter
            module.set_active([adapter_idx])
            
            for i, B in enumerate(module.flylora_B):
                requires = (i == adapter_idx)
                B.requires_grad = requires
                if requires:
                    trainable.append(B)
    return trainable


def activate_flylora(model: nn.Module, adapters: Sequence[int]) -> None:
    """Set which adapters are active for forward (summing their deltas)."""
    for module in model.modules():
        if isinstance(module, MultiFlyLoRALinear):
            module.set_active(adapters)


def flylora_state_dict(model: nn.Module) -> dict:
    """Collect only FlyLoRA buffers/params for lightweight saving."""
    return {k: v for k, v in model.state_dict().items() if "flylora_" in k}