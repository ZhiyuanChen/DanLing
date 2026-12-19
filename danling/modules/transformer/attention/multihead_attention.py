# DanLing
# Copyright (C) 2022-Present  DanLing

# This file is part of DanLing.

# DanLing is free software: you can redistribute it and/or modify
# it under the terms of the following licenses:
# - The Unlicense
# - GNU Affero General Public License v3.0 or later
# - GNU General Public License v2.0 or later
# - BSD 4-Clause "Original" or "Old" License
# - MIT License
# - Apache License 2.0

# DanLing is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# See the LICENSE file for more details.

import warnings
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _merge_masks(
    attn_bias: Optional[Tensor],
    attn_mask: Optional[Tensor],
    key_padding_mask: Optional[Tensor],
    batch_size: int,
    num_heads: int,
    source_len: int,
    dtype: torch.dtype,
) -> Tuple[Optional[Tensor], Optional[Tensor]]:
    if key_padding_mask is not None:
        if key_padding_mask.shape != (batch_size, source_len):
            raise ValueError(
                f"key_padding_mask should have shape {(batch_size, source_len)}, but got {key_padding_mask.shape}"
            )
        padding = key_padding_mask.view(batch_size, 1, 1, source_len).expand(-1, num_heads, -1, -1)
        key_padding_mask = padding.reshape(batch_size * num_heads, 1, source_len)

    # Any two offsets can cancel. Accumulate before rounding to the score
    # dtype so an intermediate sum cannot overflow FP16 or erase a small bias.
    dtype = torch.promote_types(dtype, torch.float32)
    if attn_bias is not None:
        dtype = torch.promote_types(dtype, attn_bias.dtype)
    additive = None
    blocked = None
    for mask in (attn_mask, key_padding_mask):
        if mask is None:
            continue
        if mask.is_floating_point():
            if additive is None:
                additive = mask
            else:
                dtype = torch.promote_types(dtype, torch.promote_types(additive.dtype, mask.dtype))
                additive = additive.to(dtype) + mask.to(dtype)
            # A negative-infinity exclusion takes precedence over any
            # nonfinite bias supplied by the other operands.
            if attn_bias is None and (attn_mask is None or key_padding_mask is None):
                continue
            mask = mask.isneginf()
        elif mask.dtype != torch.bool:
            raise ValueError(f"Expected a float or bool attention mask, got {mask.dtype}.")
        blocked = mask if blocked is None else blocked | mask
    if attn_bias is None:
        return additive, blocked
    if additive is not None:
        dtype = torch.promote_types(dtype, additive.dtype)
        attn_bias = attn_bias.to(dtype) + additive.to(dtype)
    return attn_bias, blocked


def _attention_weights(scores: Tensor, bias: Optional[Tensor], mask: Optional[Tensor]) -> Tensor:
    if bias is None and mask is None:
        return F.softmax(scores, dim=-1)
    dtype = scores.dtype
    # Keep small logit differences through softmax even with a large shared offset.
    if bias is not None or (mask is not None and mask.is_floating_point()):
        scores = scores.to(torch.promote_types(dtype, torch.float32))
    if bias is not None:
        scores += bias
    if mask is not None:
        if mask.dtype == torch.bool:
            scores.masked_fill_(mask, -torch.inf)
        else:
            scores += mask
    # Left padding and a causal mask can leave no visible key. Keep both
    # softmax and its backward finite, with zero weight on every blocked key.
    empty = scores.isneginf().all(dim=-1, keepdim=True)
    scores.masked_fill_(empty, 0.0)
    return F.softmax(scores, dim=-1).masked_fill(empty, 0.0).to(dtype)


class MultiHeadAttention(nn.Module):
    bias_k: Optional[Tensor]
    bias_v: Optional[Tensor]

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        attn_dropout: float = 0.0,
        scale_factor: float = 1.0,
        bias: bool = True,
        add_bias_kv: bool = False,
        add_zero_attn: bool = False,
        k_dim: Optional[int] = None,
        v_dim: Optional[int] = None,
        batch_first: bool = True,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.k_dim = k_dim if k_dim is not None else self.embed_dim
        self.v_dim = v_dim if v_dim is not None else self.embed_dim
        self._qkv_same_embed_dim = self.embed_dim == self.k_dim == self.v_dim

        self.num_heads = num_heads
        self.scale_factor = scale_factor
        self.batch_first = batch_first
        self.head_dim = self.embed_dim // self.num_heads
        self.scaling = float(self.head_dim * self.scale_factor) ** -0.5
        if not self.head_dim * self.num_heads == self.embed_dim:
            raise ValueError(f"embed_dim {self.embed_dim} not divisible by num_heads {self.num_heads}")

        self.in_proj = nn.Linear(self.embed_dim, self.embed_dim + self.k_dim + self.v_dim, bias=bias)
        self.dropout = nn.Dropout(attn_dropout)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=bias)

        if add_bias_kv:
            self.bias_k = nn.Parameter(torch.empty((1, 1, self.embed_dim)))
            self.bias_v = nn.Parameter(torch.empty((1, 1, self.embed_dim)))
        else:
            self.bias_k = self.bias_v = None

        self.add_zero_attn = add_zero_attn

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.in_proj.weight)
        if self.in_proj.bias is not None:
            nn.init.constant_(self.in_proj.bias, 0.0)
            nn.init.constant_(self.out_proj.bias, 0.0)
        if self.bias_k is not None:
            nn.init.xavier_normal_(self.bias_k)
        if self.bias_v is not None:
            nn.init.xavier_normal_(self.bias_v)

    def forward(  # pylint: disable=R0912, R0914, R0915
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attn_bias: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None,
        key_padding_mask: Optional[Tensor] = None,
        need_weights: bool = False,
        static_k: Optional[Tensor] = None,
        static_v: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        if self.batch_first:
            query, key, value = (x.transpose(0, 1) for x in (query, key, value))

        # set up shape vars
        target_len, batch_size, embed_dim = query.shape
        source_len, _, _ = key.shape
        if not key.shape[:2] == value.shape[:2]:
            raise ValueError(f"key's sequence and batch dims {key.shape[:2]} do not match value's {value.shape[:2]}")

        q, k, v = self.in_projection(query, key, value)

        # prep attention mask
        if attn_mask is not None:
            if attn_mask.dtype == torch.uint8:
                warnings.warn(
                    "attn_mask is of type uint8. This type is deprecated. Please use bool or float tensors instead.",
                    category=DeprecationWarning,
                    stacklevel=2,
                )
                attn_mask = attn_mask.to(torch.bool)
            elif not (attn_mask.is_floating_point() or attn_mask.dtype == torch.bool):
                raise ValueError(f"attn_mask should have type float or bool, but got {attn_mask.dtype}.")
            # ensure attn_mask's dim is 3
            if attn_mask.dim() == 2:
                correct_shape = (target_len, source_len)
                if attn_mask.shape != correct_shape:
                    raise ValueError(f"attn_mask should have shape {correct_shape}, but got {attn_mask.shape}.")
                attn_mask = attn_mask.unsqueeze(0)
            elif attn_mask.dim() == 3:
                correct_shape = (batch_size * self.num_heads, target_len, source_len)  # type: ignore
                if attn_mask.shape != correct_shape:
                    raise ValueError(f"attn_mask should have shape {correct_shape}, but got {attn_mask.shape}.")
            else:
                raise RuntimeError(f"attn_mask should have dimension 2 or 3, but got {attn_mask.dim()}.")

        # prep key padding mask
        if key_padding_mask is not None and key_padding_mask.dtype == torch.uint8:
            warnings.warn(
                "key_padding_mask is of type uint8. This type is deprecated. Please use bool or float tensors instead.",
                category=DeprecationWarning,
                stacklevel=2,
            )
            key_padding_mask = key_padding_mask.to(torch.bool)

        # add bias along batch dimension (currently second)
        if self.bias_k is not None and self.bias_v is not None:
            assert static_k is None, "bias cannot be added to static key."
            assert static_v is None, "bias cannot be added to static value."
            k = torch.cat([k, self.bias_k.repeat(1, batch_size, 1)])
            v = torch.cat([v, self.bias_v.repeat(1, batch_size, 1)])
            if attn_mask is not None:
                attn_mask = F.pad(attn_mask, (0, 1))
            if key_padding_mask is not None:
                key_padding_mask = F.pad(key_padding_mask, (0, 1))
        else:
            assert self.bias_k is None
            assert self.bias_v is None

        # reshape q, k, v for multihead attention and make em batch first
        q = q.reshape(target_len, batch_size * self.num_heads, self.head_dim).transpose(0, 1)
        k = k.reshape(-1, batch_size * self.num_heads, self.head_dim).transpose(0, 1) if static_k is None else static_k
        v = v.reshape(-1, batch_size * self.num_heads, self.head_dim).transpose(0, 1) if static_v is None else static_v

        if static_k is not None:
            correct_shape = (  # type: ignore
                batch_size * self.num_heads,
                static_k.shape[1],
                self.head_dim,
            )
            if static_k.shape != correct_shape:
                raise ValueError(f"static_k should have shape {correct_shape}, but got {static_k.shape}.")
        if static_v is not None:
            correct_shape = (  # type: ignore
                batch_size * self.num_heads,
                static_v.shape[1],
                self.head_dim,
            )
            if static_v.shape != correct_shape:
                raise ValueError(f"static_v should have shape {correct_shape}, but got {static_v.shape}.")

        # add zero attention along batch dimension (now first)
        if self.add_zero_attn:
            zero_attn_shape = (batch_size * self.num_heads, 1, self.head_dim)
            k = torch.cat([k, torch.zeros(zero_attn_shape, dtype=k.dtype, device=k.device)], dim=1)
            v = torch.cat([v, torch.zeros(zero_attn_shape, dtype=v.dtype, device=v.device)], dim=1)
            if attn_mask is not None:
                attn_mask = F.pad(attn_mask, (0, 1))
            if key_padding_mask is not None:
                key_padding_mask = F.pad(key_padding_mask, (0, 1))

        # update source sequence length after adjustments
        if attn_bias is not None and attn_bias.ndim and attn_bias.size(-1) == source_len and k.size(1) > source_len:
            attn_bias = F.pad(attn_bias, (0, k.size(1) - source_len))
        source_len = k.shape[1]

        attn_bias, attn_mask = _merge_masks(
            attn_bias, attn_mask, key_padding_mask, batch_size, self.num_heads, source_len, q.dtype
        )

        # (deep breath) calculate attention and out projection
        attn_output, attn_output_weights = self.attention(q, k, v, attn_bias, attn_mask)
        attn_output = attn_output.transpose(0, 1).reshape(target_len, batch_size, embed_dim)
        attn_output = self.out_projection(attn_output)

        # attn_output_weights is set to torch.empty(0, requires_grad=False) to avoid errors in DDP
        attn_output_weights = (
            attn_output_weights.view(batch_size, self.num_heads, target_len, source_len)
            if need_weights
            else torch.empty(0, requires_grad=False)
        )

        if self.batch_first:
            return attn_output.transpose(0, 1), attn_output_weights
        return attn_output, attn_output_weights

    def in_projection(self, q: Tensor, k: Tensor, v: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        if k is v:
            # self-attention
            if q is k:
                return self.in_proj(q).split((self.embed_dim, self.k_dim, self.v_dim), dim=-1)
            # encoder-decoder attention
            w_q, w_kv = self.in_proj.weight.split((self.embed_dim, self.k_dim + self.v_dim))
            b_q, b_kv = None, None
            if self.in_proj.bias is not None:
                b_q, b_kv = self.in_proj.bias.split((self.embed_dim, self.k_dim + self.v_dim))
            return (F.linear(q, w_q, b_q),) + F.linear(k, w_kv, b_kv).split((self.k_dim, self.v_dim), dim=-1)
        w_q, w_k, w_v = self.in_proj.weight.split((self.embed_dim, self.k_dim, self.v_dim))
        b_q, b_k, b_v = None, None, None
        if self.in_proj.bias is not None:
            b_q, b_k, b_v = self.in_proj.bias.split((self.embed_dim, self.k_dim, self.v_dim))
        return F.linear(q, w_q, b_q), F.linear(k, w_k, b_k), F.linear(v, w_v, b_v)

    def attention(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        attn_bias: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        q = q * self.scaling
        # (B, Nt, E) x (B, E, Ns) -> (B, Nt, Ns)
        attn = torch.bmm(q, k.transpose(-2, -1))
        attn = _attention_weights(attn, attn_bias, attn_mask)
        attn = self.dropout(attn)
        # (B, Nt, Ns) x (B, Ns, E) -> (B, Nt, E)
        output = torch.bmm(attn, v)
        return output, attn

    def out_projection(self, attn_output: Tensor) -> Tensor:
        return self.out_proj(attn_output)
