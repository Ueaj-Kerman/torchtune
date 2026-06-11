# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Optional, Union

import torch
import torch.nn as nn


class JEPAKVPredictionLoss(nn.Module):
    """
    JEPA-inspired auxiliary loss for autoregressive transformers that predicts
    the next token's KV state.

    For each token position i, auxiliary projection heads predict:
        pred_k[i] ≈ k[i+1]
        pred_v[i] ≈ v[i+1]

    where k and v are the actual key/value states from the model's attention layer.
    The targets are stop-graded to create asymmetric learning (JEPA-style).

    Args:
        embed_dim (int): Dimension of the hidden states (input to k_proj/v_proj).
        num_kv_heads (int): Number of key/value heads in the attention layer.
        head_dim (int): Dimension of each attention head.
        k_proj (nn.Module): Reference to the model's k_proj layer (for computing targets).
        v_proj (nn.Module): Reference to the model's v_proj layer (for computing targets).
        loss_weight (float): Scaling factor for the loss. Default: 0.1.
        predict_k (bool): Whether to predict K states. Default: True.
        predict_v (bool): Whether to predict V states. Default: True.
    """

    def __init__(
        self,
        embed_dim: int,
        num_kv_heads: int,
        head_dim: int,
        k_proj: nn.Module,
        v_proj: nn.Module,
        loss_weight: float = 0.1,
        predict_k: bool = True,
        predict_v: bool = True,
    ):
        super().__init__()
        if not predict_k and not predict_v:
            raise ValueError("At least one of predict_k or predict_v must be True")

        self.kv_dim = num_kv_heads * head_dim
        self.loss_weight = loss_weight
        self.predict_k = predict_k
        self.predict_v = predict_v

        # References to model's projections (for computing targets)
        self.k_proj = k_proj
        self.v_proj = v_proj

        # Auxiliary projections for prediction
        if predict_k:
            self.aux_k_proj = nn.Linear(embed_dim, self.kv_dim, bias=False)
        if predict_v:
            self.aux_v_proj = nn.Linear(embed_dim, self.kv_dim, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        seq_lens: Optional[Union[torch.Tensor, list[torch.Tensor]]] = None,
    ) -> torch.Tensor:
        """
        Compute the JEPA-KV next-token prediction loss.

        Args:
            hidden_states (torch.Tensor): Hidden states input to k_proj/v_proj.
                Shape: [batch_size, seq_len, embed_dim].
            seq_lens (Optional): Document lengths for packed sequences.
                If None, treats entire sequence as one document.

        Returns:
            torch.Tensor: Scalar loss value.
        """
        b, s, d = hidden_states.shape
        device = hidden_states.device

        if s <= 1:
            return torch.tensor(0.0, device=device)

        total_loss = torch.tensor(0.0, device=device)

        # Compute actual K/V states (targets) - STOP GRAD
        with torch.no_grad():
            if self.predict_k:
                actual_k = self.k_proj(hidden_states)  # [b, s, kv_dim]
            if self.predict_v:
                actual_v = self.v_proj(hidden_states)  # [b, s, kv_dim]

        # Compute predictions
        if self.predict_k:
            pred_k = self.aux_k_proj(hidden_states)  # [b, s, kv_dim]
        if self.predict_v:
            pred_v = self.aux_v_proj(hidden_states)  # [b, s, kv_dim]

        # Build mask for valid positions (respecting doc boundaries)
        mask = self._build_next_token_mask(b, s, seq_lens, device)

        # Next-token prediction: pred[i] -> target[i+1]
        if self.predict_k:
            # pred_k[:, :-1] predicts actual_k[:, 1:]
            loss_k = self._masked_mse(pred_k[:, :-1], actual_k[:, 1:], mask)
            total_loss = total_loss + loss_k

        if self.predict_v:
            loss_v = self._masked_mse(pred_v[:, :-1], actual_v[:, 1:], mask)
            total_loss = total_loss + loss_v

        return self.loss_weight * total_loss

    def _masked_mse(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute MSE loss with masking."""
        sq_error = (pred - target) ** 2
        masked_sq_error = sq_error * mask.unsqueeze(-1)
        return masked_sq_error.sum() / (mask.sum() * self.kv_dim).clamp(min=1)

    def _build_next_token_mask(
        self,
        batch_size: int,
        seq_len: int,
        seq_lens: Optional[Union[torch.Tensor, list[torch.Tensor]]],
        device: torch.device,
    ) -> torch.Tensor:
        """
        Build mask for next-token prediction respecting document boundaries.

        Position i is valid if position i+1 exists within the same document.
        Returns mask of shape [batch_size, seq_len-1].
        """
        # Default: all positions valid except last
        mask = torch.ones(batch_size, seq_len - 1, device=device)

        if seq_lens is None:
            return mask

        # Convert seq_lens to list format if needed
        if isinstance(seq_lens, torch.Tensor) and seq_lens.dim() == 2:
            seq_lens = [sl[sl > 0] for sl in seq_lens]

        # Mask out positions at document boundaries
        for batch_idx in range(batch_size):
            batch_seq_lens = seq_lens[batch_idx]
            if isinstance(batch_seq_lens, torch.Tensor):
                batch_seq_lens = batch_seq_lens.tolist()

            pos = 0
            for doc_len in batch_seq_lens:
                doc_len = int(doc_len)
                if doc_len > 0:
                    # Last position of each doc can't predict next (it's in different doc)
                    last_pos = pos + doc_len - 1
                    if last_pos < seq_len - 1:  # Only if within mask range
                        mask[batch_idx, last_pos] = 0.0
                pos += doc_len

        return mask
